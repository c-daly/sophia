"""Choose an answer to an explicit query using Sophia's committed evidence."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from logos_events.language import (
    AbstainAct,
    CommunicativeIntent,
    DeferAct,
    Evidence,
    InformAct,
    LanguageDecision,
    RelationIntent,
    first_decision_id,
    user_generation,
    user_observation_id,
    user_proposal_id,
)
from pydantic import JsonValue, ValidationError

from sophia.cognition.directed_relation_selection import DirectedRelationSelector
from sophia.cognition.experience import AdmissionReceipt, ExperienceKind, canonical_json
from sophia.cognition.language_decisions import (
    InvalidLanguageDecision,
    LanguageDecisionPublication,
    LanguageDecisionPublisher,
)
from sophia.cognition.shared_mention_selection import select_shared_mention
from sophia.ingestion.association_delivery import (
    GraphProcessingResult,
    ResolvedMention,
    association_query_event_id,
    graph_annotation_event_id,
)
from sophia.ingestion.association_store import (
    AssociationDeliveryPlan,
    StoredAssociationPlan,
)

if TYPE_CHECKING:
    from sophia.ingestion.association_delivery import AssociationDelivery
    from sophia.ingestion.conversation_delivery import ConversationDelivery

logger = logging.getLogger(__name__)


def _matches_span(
    mention: ResolvedMention, nodes: object, text: str, requested: str
) -> bool:
    """Match the original literal to the exact node Hermes normalized."""
    if not isinstance(nodes, list) or mention.index >= len(nodes):
        return False
    node = nodes[mention.index]
    if not isinstance(node, dict) or node.get("name") != mention.name:
        return False
    props = node.get("properties")
    if not isinstance(props, dict):
        return False
    start, end = props.get("start"), props.get("end")
    return (
        type(start) is int
        and type(end) is int
        and 0 <= start < end <= len(text)
        and text[start:end].casefold() == requested.casefold()
        and not (start and re.match(r"\w", text[start - 1]))
        and not (end < len(text) and re.match(r"\w", text[end]))
    )


@dataclass(frozen=True)
class _ProposalView:
    """Selection input shared by live and verified retained proposals."""

    event_id: str
    conversation_id: str
    request_id: str
    source: str
    role: str
    generation: str | None
    related_event_ids: tuple[str, ...]
    payload: dict[str, JsonValue]


class LanguageSelection:
    """Select for an attributed proposal query or verified caller intent.

    Graph processing establishes identities. Relation lookup and association
    supply separate evidence. A retained decision is authoritative on retry.
    """

    def __init__(
        self,
        publisher: LanguageDecisionPublisher,
        relations: DirectedRelationSelector,
        *,
        caller_intents: bool = True,
    ) -> None:
        self._publisher = publisher
        self._relations = relations
        self._caller_intents = caller_intents

    def process(
        self,
        delivery: ConversationDelivery,
        graph: GraphProcessingResult,
        annotation: AdmissionReceipt,
        plan: StoredAssociationPlan | None,
        association_available: bool,
    ) -> LanguageDecisionPublication | None:
        return self._select(
            _ProposalView(
                delivery.event_id,
                delivery.conversation_id,
                delivery.request_id,
                delivery.source,
                delivery.role,
                delivery.generation,
                delivery.related_event_ids,
                delivery.payload,
            ),
            graph,
            annotation,
            plan,
            association_available,
        )

    def recover_observation(
        self, delivery: ConversationDelivery, associations: AssociationDelivery | None
    ) -> LanguageDecisionPublication | None:
        """Select after a raw user observation arrives behind its completed proposal."""
        if (
            delivery.kind != "experience"
            or delivery.source != "hermes"
            or delivery.role != "user"
            or delivery.experience_kind != ExperienceKind.OBSERVATION
            or delivery.event_id
            != user_observation_id(delivery.conversation_id, delivery.request_id)
        ):
            return None

        proposal_id = user_proposal_id(delivery.conversation_id, delivery.request_id)
        prior = self._publisher.read_occurrence(proposal_id)
        if prior is None:
            return None
        proposal, proposal_receipt = prior
        content = proposal.content
        payload = content.get("payload") if isinstance(content, dict) else None
        generation = content.get("generation") if isinstance(content, dict) else None
        if (
            proposal.kind != ExperienceKind.PROPOSAL
            or proposal.source != "hermes"
            or proposal.role != "user"
            or proposal.conversation_id != delivery.conversation_id
            or proposal.request_id != delivery.request_id
            or delivery.event_id not in proposal.related_event_ids
            or not isinstance(payload, dict)
            or not isinstance(generation, str)
            or generation
            != user_generation(
                delivery.conversation_id, delivery.request_id, delivery.occurred_at
            )
        ):
            logger.warning("Late observation's retained proposal disagrees")
            return None

        if not self.has_query(payload):
            return None

        retained = self._publisher.read_occurrence(
            graph_annotation_event_id(proposal_id)
        )
        if retained is None:
            return None
        annotation, annotation_receipt = retained
        material = annotation.content
        if (
            annotation.kind != ExperienceKind.PROCESSING_RESULT
            or annotation.source != "sophia"
            or annotation.role != "graph_annotation"
            or (annotation.life_id, annotation.conversation_id, annotation.request_id)
            != (proposal.life_id, proposal.conversation_id, proposal.request_id)
            or annotation.related_event_ids != (proposal_id,)
            or annotation_receipt.sequence <= proposal_receipt.sequence
            or not isinstance(material, dict)
            or material.get("status") != "completed"
            or material.get("proposal_id") != proposal_id
        ):
            logger.warning("Late observation's retained graph annotation disagrees")
            return None
        try:
            graph = GraphProcessingResult.model_validate(material.get("result"))
            completed_at = datetime.fromisoformat(graph.processing_completed_at)
            if completed_at.tzinfo is None:
                completed_at = completed_at.replace(tzinfo=UTC)
        except (ValidationError, ValueError):
            logger.warning("Late observation's retained graph result is invalid")
            return None
        if (
            annotation.occurred_at != completed_at
            or annotation.produced_at != completed_at
        ):
            logger.warning(
                "Late observation's retained graph outcome timestamp disagrees"
            )
            return None

        return self._select(
            _ProposalView(
                proposal.event_id,
                proposal.conversation_id,
                proposal.request_id,
                proposal.source,
                proposal.role,
                generation,
                proposal.related_event_ids,
                payload,
            ),
            graph,
            annotation_receipt,
            None,
            False,
            recovering=True,
            recover_association=(
                (
                    lambda: associations.recover_committed(
                        proposal_receipt,
                        annotation,
                        annotation_receipt,
                        payload,
                        graph,
                        self._publisher.read_occurrence,
                    )
                )
                if associations is not None
                else None
            ),
        )

    def has_query(self, payload: dict[str, JsonValue]) -> bool:
        """Skip decision preparation entirely for ordinary proposals."""
        metadata = payload.get("metadata")
        return payload.get("query") is not None or (
            self._caller_intents
            and isinstance(metadata, dict)
            and "language_intent" in metadata
        )

    def _select(
        self,
        delivery: _ProposalView,
        graph: GraphProcessingResult,
        annotation: AdmissionReceipt,
        plan: StoredAssociationPlan | None,
        association_available: bool,
        *,
        recovering: bool = False,
        recover_association: (
            Callable[[], tuple[StoredAssociationPlan | None, bool] | None] | None
        ) = None,
    ) -> LanguageDecisionPublication | None:
        if (
            delivery.source != "hermes"
            or delivery.role != "user"
            or delivery.generation is None
        ):
            return None
        if not self.has_query(delivery.payload):
            return None

        event_id = user_observation_id(delivery.conversation_id, delivery.request_id)
        if event_id not in delivery.related_event_ids:
            logger.warning("Language intent has no originating user observation")
            return None
        retained = self._publisher.read_occurrence(event_id)
        if retained is None:
            logger.warning("Language intent's originating observation is absent")
            return None
        observed, user_receipt = retained
        if (
            observed.kind != ExperienceKind.OBSERVATION
            or observed.source != "hermes"
            or observed.role != "user"
            or observed.conversation_id != delivery.conversation_id
            or observed.request_id != delivery.request_id
            or user_generation(
                observed.conversation_id, observed.request_id, observed.occurred_at
            )
            != delivery.generation
        ):
            logger.warning("Language intent's originating observation disagrees")
            return None

        # The original raw request is the authority for explicit caller input.
        content = observed.content
        payload = content.get("payload") if isinstance(content, dict) else None
        request = payload.get("request") if isinstance(payload, dict) else None
        source_text = payload.get("text") if isinstance(payload, dict) else None
        if (
            not isinstance(source_text, str)
            or delivery.payload.get("raw_text") != source_text
        ):
            logger.warning(
                "Language intent's proposal text differs from the observation"
            )
            return None
        original_metadata = (
            request.get("metadata") if isinstance(request, dict) else None
        )
        metadata = delivery.payload.get("metadata")
        generated = delivery.payload.get("query")
        try:
            if generated is not None:
                # The proposal owns this interpretation. Only caller-authored
                # intent must also be present on the original request.
                if (
                    delivery.event_id
                    != user_proposal_id(delivery.conversation_id, delivery.request_id)
                    or delivery.related_event_ids != (event_id,)
                    or delivery.payload.get("proposed_edges")
                    or (isinstance(metadata, dict) and "language_intent" in metadata)
                    or (
                        isinstance(original_metadata, dict)
                        and "language_intent" in original_metadata
                    )
                ):
                    return None
                intent = CommunicativeIntent.model_validate_json(
                    canonical_json({"query": generated})
                )
                if (
                    isinstance(intent.query, RelationIntent)
                    and "direction" not in intent.query.model_fields_set
                ):
                    return None
            else:
                if (
                    not isinstance(original_metadata, dict)
                    or "language_intent" not in original_metadata
                    or not isinstance(metadata, dict)
                ):
                    logger.warning(
                        "Language intent is absent from the original user request"
                    )
                    return None
                intent = CommunicativeIntent.model_validate_json(
                    canonical_json(original_metadata["language_intent"])
                )
                proposed_intent = CommunicativeIntent.model_validate_json(
                    canonical_json(metadata["language_intent"])
                )
                if proposed_intent != intent:
                    logger.warning("Language intent changed during proposal extraction")
                    return None
        except ValueError:
            logger.warning("Language intent is invalid")
            return None

        life_id = annotation.life_id
        decision_id = first_decision_id(
            life_id, delivery.conversation_id, delivery.request_id, delivery.generation
        )
        prior = self._publisher.read_decision(decision_id)
        if prior is not None:
            return self._publisher.publish(prior)
        if recover_association is not None:
            recovered = recover_association()
            if recovered is None:
                return None
            plan, association_available = recovered

        query = intent.query
        names = (
            (query.anchor_name,)
            if isinstance(query, RelationIntent)
            else query.cue_names
        )
        grounded: list[str] = []
        act: InformAct | AbstainAct | DeferAct
        evidence: tuple[Evidence, ...] = ()
        late = user_receipt.sequence > annotation.sequence
        basis = user_receipt if late else annotation
        decided_at = annotation.occurred_at
        for name in names:
            if not re.search(
                r"(?<!\w)" + re.escape(name.casefold()) + r"(?!\w)",
                source_text.casefold(),
            ):
                act = DeferAct(
                    reason="A requested mention was absent from the observation."
                )
                break
            matches = {
                mention.node_uuid
                for mention in graph.resolved_mentions
                if mention.name.casefold() == name.casefold()
                or (
                    generated is not None
                    and _matches_span(
                        mention,
                        delivery.payload.get("proposed_nodes"),
                        source_text,
                        name,
                    )
                )
            }
            if len(matches) != 1:
                act = (
                    AbstainAct(reason="ambiguous_reference")
                    if matches
                    else DeferAct(reason="A requested mention could not be grounded.")
                )
                break
            grounded.append(next(iter(matches)))
        else:
            if len(set(grounded)) != len(grounded):
                act = AbstainAct(reason="ambiguous_reference")
            elif isinstance(query, RelationIntent):
                try:
                    selected = self._relations.select(
                        anchor_uuid=grounded[0],
                        relation=query.relation,
                        direction=query.direction,
                        conversation_id=delivery.conversation_id,
                        request_id=delivery.request_id,
                        user_generation=delivery.generation,
                        basis=basis,
                        grounding_annotation=annotation if late else None,
                    )
                except ValueError as error:
                    if late or recovering:
                        raise InvalidLanguageDecision(
                            "invalid recovered relation selection"
                        ) from error
                    raise
                act, evidence, basis, decided_at = (
                    selected.act,
                    selected.evidence,
                    selected.basis,
                    selected.decided_at,
                )
            else:
                if isinstance(plan, AssociationDeliveryPlan):
                    query_record = self._publisher.read_occurrence(
                        association_query_event_id(delivery.event_id)
                    )
                    if query_record is not None:
                        occurrence, query_receipt = query_record
                        if (
                            occurrence.source == "sophia"
                            and occurrence.role == "association_query"
                            and occurrence.request_id == delivery.request_id
                            and occurrence.conversation_id == delivery.conversation_id
                            and occurrence.content
                            == plan.result.model_dump(mode="json")
                        ):
                            if query_receipt.sequence > basis.sequence:
                                basis = query_receipt
                            decided_at = plan.prepared_at
                        else:
                            plan = None
                    else:
                        plan = None
                selected_mention = select_shared_mention(
                    tuple(grounded),
                    plan,
                    context_valid=association_available,
                    life_id=life_id,
                )
                act, evidence = selected_mention.act, selected_mention.evidence

        if late or recovering:
            # Selection happens only after the originating raw material has
            # actually been admitted, regardless of its earlier source time.
            decided_at = datetime.now(UTC)

        decision = LanguageDecision(
            decision_id=decision_id,
            life_id=life_id,
            conversation_id=delivery.conversation_id,
            request_id=delivery.request_id,
            user_event_id=event_id,
            user_generation=delivery.generation,
            based_on_sequence=basis.sequence,
            decided_at=decided_at,
            act=act,
            evidence=evidence,
        )
        publication = self._publisher.publish(decision)
        if publication.status == "unavailable":
            # The inference remains durable; do not hold subsequent proposals.
            logger.warning("Language decision retained with projection unavailable")
        return publication
