"""Coordinate graph binding, a single recall attempt and durable context reuse."""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timezone
from typing import Any
from uuid import NAMESPACE_URL, uuid5

import torch
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from sophia.cognition.associative_enrichment import (
    AssociationQuery,
    AssociationQueryInspection,
    AssociationResult,
    GraphAnnotation,
    context_item,
    recalled_event_ids,
)
from sophia.cognition.experience import (
    AdmissionReceipt,
    Experience,
    ExperienceKind,
    canonical_json,
)
from sophia.cognition.experience_service import ExperienceCoordinator
from sophia.cognition.experience_store import OwnershipError
from sophia.cognition.graph_bindings import GraphBinding, GraphBindingRegistry
from sophia.ingestion.association_store import (
    AssociationDeliveryPlan,
    AssociationPlanStore,
    AssociationStoreError,
    StoredAssociationPlan,
)

logger = logging.getLogger(__name__)


class ResolvedMention(BaseModel):
    model_config = ConfigDict(frozen=True)

    index: int = Field(ge=0)
    name: str
    node_uuid: str = Field(min_length=1)


class GraphProcessingResult(BaseModel):
    """The existing processor's completed output, including actual resolutions."""

    model_config = ConfigDict(frozen=True, extra="allow")

    stored_node_ids: list[str]
    stored_edge_ids: list[str]
    resolved_mentions: tuple[ResolvedMention, ...] = ()
    relevant_context: list[dict[str, JsonValue]]
    processing_completed_at: str


def _event_id(stage: str, proposal_id: str) -> str:
    return str(uuid5(NAMESPACE_URL, f"sophia:{stage}:{proposal_id}"))


def association_query_event_id(proposal_id: str) -> str:
    """Identity of the retained query outcome associated with a proposal."""
    return _event_id("association-query", proposal_id)


class AssociationDelivery:
    """Prepare one immutable decision and commit its separate occurrences.

    The existing graph annotation is independently retained. The bound material
    records the next cognitive processing stage and its actual cues. It is the
    only stage that receives graph binding vectors; recalled evidence cannot
    recursively become new cue-bearing source observations.
    """

    def __init__(
        self,
        experiences: ExperienceCoordinator,
        bindings: GraphBindingRegistry,
        plans: AssociationPlanStore,
    ) -> None:
        self._experiences = experiences
        self._bindings = bindings
        self._plans = plans
        self._query = AssociationQuery(experiences, bindings)

    def _ground_mentions(
        self,
        proposal: dict[str, JsonValue],
        graph: GraphProcessingResult,
        event_id: str,
    ) -> tuple[tuple[GraphBinding, ...], bool, str | None]:
        nodes = proposal.get("proposed_nodes")
        expected = {
            index: name.strip()
            for index, node in enumerate(nodes if isinstance(nodes, list) else [])
            if isinstance(node, dict)
            and isinstance(name := node.get("name"), str)
            and name.strip()
        }
        seen: set[int] = set()
        grounded: dict[str, GraphBinding] = {}
        complete = True
        failure: str | None = None
        for mention in graph.resolved_mentions:
            if mention.index in seen or expected.get(mention.index) != mention.name:
                complete = False
                continue
            seen.add(mention.index)
            try:
                binding = self._bindings.establish(
                    mention.node_uuid, mention.name, event_id
                )
            except OwnershipError:
                raise
            except Exception as error:
                logger.warning(
                    "Graph binding unavailable for %s (%s)",
                    mention.node_uuid,
                    type(error).__name__,
                )
                complete = False
                failure = type(error).__name__
                continue
            if binding is None:
                complete = False
                continue
            grounded.setdefault(binding.reference.binding_id, binding)
        complete = complete and seen == set(expected)
        return tuple(grounded.values()), complete, failure

    def prepare(
        self,
        receipt: AdmissionReceipt,
        graph_annotation: Experience,
        proposal: dict[str, JsonValue],
        graph_result: dict[str, Any],
    ) -> StoredAssociationPlan | None:
        """Capture the applicable earlier history before admitting bound material."""
        proposal_id = receipt.event_id
        if (
            receipt.life_id != self._experiences.life_id
            or graph_annotation.life_id != receipt.life_id
        ):
            raise AssociationStoreError("graph annotation belongs to a different life")
        graph = GraphProcessingResult.model_validate(graph_result)
        graph_material = graph.model_dump(mode="json")
        digest = hashlib.sha256(
            canonical_json(
                {"proposal": proposal, "graph_result": graph_material}
            ).encode()
        ).hexdigest()
        retained = self._plans.load(proposal_id)
        if retained is not None:
            if retained.input_digest != digest:
                raise AssociationStoreError("associative delivery input changed")
            return retained
        # Deployments may already contain the completed #154 annotation for a
        # replayed delivery. Do not retroactively perform a new cognitive act.
        if self._plans.has_committed_annotation(graph_annotation.event_id):
            return None

        # The source proposal is already durably admitted and the graph result
        # is complete. Establish provenance against that existing occurrence.
        bindings, complete, failure = self._ground_mentions(
            proposal, graph, proposal_id
        )
        references = tuple(binding.reference for binding in bindings)
        annotation = GraphAnnotation(
            proposal_event_id=proposal_id,
            proposal=proposal,
            graph_result=graph_material,
            bindings=references,
            bindings_complete=complete,
        )
        inspection: list[AssociationQueryInspection] = []
        if failure is not None:
            result = AssociationResult(
                status="unavailable",
                cues=references,
                associated=None,
                evidence=(),
                matched_count=0,
                reason=failure,
            )
        else:
            result = self._query.query(
                bindings,
                bindings_complete=complete,
                conversation_id=graph_annotation.conversation_id,
                request_id=graph_annotation.request_id,
                before_sequence=receipt.sequence,
                inspection=inspection.append,
            )
        return self._plans.save(
            proposal_id,
            AssociationDeliveryPlan(
                input_digest=digest,
                prepared_at=datetime.now(timezone.utc),
                annotation=annotation,
                result=result,
                inspection=inspection[0] if inspection else None,
            ),
        )

    def commit(
        self, plan: StoredAssociationPlan, graph_annotation: Experience
    ) -> dict[str, Any] | None:
        """Retain the prepared representation and actual query outcome once."""
        proposal_id = plan.annotation.proposal_event_id
        bound_id = _event_id("graph-bound-annotation", proposal_id)
        # Read persisted exact bytes, including historical bindings that have
        # since ceased to be current. Publication reuses the original decision.
        cues = [
            self._bindings.read(reference).cue for reference in plan.annotation.bindings
        ]
        self._experiences.admit(
            Experience(
                life_id=graph_annotation.life_id,
                event_id=bound_id,
                conversation_id=graph_annotation.conversation_id,
                request_id=graph_annotation.request_id,
                kind=ExperienceKind.PROCESSING_RESULT,
                source="sophia",
                role="graph_bound_annotation",
                occurred_at=plan.prepared_at,
                produced_at=plan.prepared_at,
                related_event_ids=(proposal_id, graph_annotation.event_id),
                content_json=canonical_json(plan.annotation.model_dump(mode="json")),
            ),
            torch.stack(cues) if cues else None,
        )

        result = plan.result
        recalled_ids = recalled_event_ids(result)
        self._experiences.admit(
            Experience(
                life_id=graph_annotation.life_id,
                event_id=association_query_event_id(proposal_id),
                conversation_id=graph_annotation.conversation_id,
                request_id=graph_annotation.request_id,
                kind=(
                    ExperienceKind.RECOLLECTION
                    if recalled_ids
                    else ExperienceKind.PROCESSING_RESULT
                ),
                source="sophia",
                role="association_query",
                occurred_at=plan.prepared_at,
                produced_at=plan.prepared_at,
                related_event_ids=(bound_id, *recalled_ids),
                content_json=canonical_json(result.model_dump(mode="json")),
            )
        )
        item = context_item(result)
        if item is None or result.associated is None:
            return None
        # The retained decision describes what was recalled at preparation.
        # Before presenting it as current context, confirm the live references
        # still support that decision; never query for a different result on replay.
        try:
            for reference in (*result.cues, result.associated):
                if self._bindings.resolve(reference) is None:
                    logger.info(
                        "Withholding association with changed graph binding for %s",
                        proposal_id,
                    )
                    return None
        except OwnershipError:
            raise
        except Exception as error:
            logger.warning(
                "Withholding association whose binding cannot be verified for %s (%s)",
                proposal_id,
                type(error).__name__,
            )
            return None
        association = item.get("association")
        if isinstance(association, dict):
            association["query_event_id"] = proposal_id
            association["qualified_at"] = plan.prepared_at.isoformat()
        return item
