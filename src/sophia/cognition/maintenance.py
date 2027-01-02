"""Consult earlier evidence and admit committed HCG edits as ordinary experiences."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
import logging
from threading import Lock
from typing import Any

from logos_events.language import user_observation_id
from pydantic import JsonValue, ValidationError
import torch

from sophia.cognition.associative_enrichment import GraphAnnotation
from sophia.cognition.experience import (
    WIDTH,
    Experience,
    ExperienceKind,
    canonical_json,
)
from sophia.cognition.experience_content import text_cues
from sophia.cognition.experience_service import ExperienceCoordinator
from sophia.cognition.experience_store import Neo4jExperienceStore
from sophia.cognition.graph_bindings import resolved_cue
from sophia.hcg_client.relationships import Change, Evidence, Relationship
from sophia.ingestion.association_delivery import graph_annotation_event_id
from sophia.ingestion.proposal_processing_store import OwnedTransaction
from sophia.ingestion.relationship_reports import (
    report_origin,
    reported_claim,
    resolve,
    resolved_names,
)

logger = logging.getLogger(__name__)


def _material(change: Change) -> tuple[str, torch.Tensor]:
    """Use the transaction's snapshot even after a rename, withdrawal or restart."""
    claim = change.claim
    trigger = change.evidence.trigger
    participants = [claim.source, claim.target]
    if trigger:
        participants.extend((trigger[0], trigger[2]))
    descriptions: dict[str, JsonValue] = {}
    names: list[str] = []
    cues = []
    for key in dict.fromkeys(participants):
        resolved = resolved_cue(change.nodes.get(key, {}), key)
        if not resolved:
            raise ValueError("A relationship change lacks grounded endpoint material")
        name, node_type, cue = resolved
        descriptions[key] = {"name": name, "type": node_type, "node_uuid": key}
        names.append(name)
        cues.append(cue)

    content: dict[str, JsonValue] = {
        "operation": change.operation,
        "relation": claim.relation,
        "subject": descriptions[claim.source],
        "object": descriptions[claim.target],
        "edge_uuid": change.edge,
        "reason": change.evidence.reason,
        "origin_id": change.evidence.origin,
        "supporting_event_ids": list(change.evidence.supporting),
        "opposing_event_ids": list(change.evidence.opposing),
    }
    if trigger:
        source, relation, target, edge = trigger
        content["trigger"] = {
            "subject": descriptions[source],
            "relation": relation,
            "object": descriptions[target],
            "edge_uuid": edge,
        }
    return canonical_json(content), torch.cat(
        [torch.stack(cues), text_cues(" ".join(names), WIDTH)]
    )


def _position(annotation: GraphAnnotation, claim: Relationship) -> bool | None:
    """Check direction and original resolution independently of the retrieval cue."""
    edges = annotation.proposal.get("proposed_edges")
    mentions = annotation.graph_result.get("resolved_mentions")
    if not isinstance(edges, list) or not isinstance(mentions, list):
        return None
    names = resolved_names(item for item in mentions if isinstance(item, dict))
    reports = {
        sign
        for edge in edges
        if isinstance(edge, dict)
        and not edge.get("bidirectional")
        and resolve(edge, names) == claim
        and (sign := reported_claim(edge)) is not None
    }
    return next(iter(reports)) if len(reports) == 1 else None


class RelationshipReview:
    """Look up evidence before a decision. Delivery never repeats that decision."""

    def __init__(self, hcg: Any, experiences: ExperienceCoordinator):
        self._hcg = hcg
        self._experiences = experiences
        self._lock = Lock()

    @property
    def life_id(self) -> str:
        return self._experiences.life_id

    @property
    def owned_transaction(self) -> OwnedTransaction:
        return self._experiences.run_owned_transaction

    def _original(self, recalled: Experience, annotation: GraphAnnotation) -> bool:
        """An annotation must refer to an actual user occurrence in this life."""
        proposal_id = annotation.proposal_event_id
        result_id = graph_annotation_event_id(proposal_id)
        if (
            recalled.life_id != self.life_id
            or report_origin(annotation.proposal, proposal_id)
            != recalled.conversation_id
            or annotation.proposal.get("correlation_id") != recalled.request_id
            or recalled.related_event_ids != (proposal_id, result_id)
        ):
            return False
        journal = Neo4jExperienceStore(self._hcg.driver, self._hcg.database)
        origin_id = user_observation_id(recalled.conversation_id, recalled.request_id)
        events = []
        for key in (origin_id, proposal_id, result_id):
            entry = journal.inspect_entry(self.life_id, key)
            if entry is None:
                return False
            event, _ = self._experiences.read_committed_occurrence(entry)
            if (event.conversation_id, event.request_id) != (
                recalled.conversation_id,
                recalled.request_id,
            ):
                return False
            events.append(event)
        original, proposal, result = events
        source, material, completed = original.content, proposal.content, result.content
        if (
            not isinstance(source, dict)
            or not isinstance(material, dict)
            or not isinstance(completed, dict)
        ):
            return False
        text = source.get("payload")
        graph_result = completed.get("result")
        return (
            original.kind == ExperienceKind.OBSERVATION
            and original.role == "user"
            and original.source == "hermes"
            and isinstance(text, dict)
            and isinstance(text.get("text"), str)
            and text["text"] == annotation.proposal.get("raw_text")
            and proposal.kind == ExperienceKind.PROPOSAL
            and proposal.role == "user"
            and proposal.source == "hermes"
            and proposal.related_event_ids == (origin_id,)
            and material.get("payload") == annotation.proposal
            and result.source == "sophia"
            and result.role == "graph_annotation"
            and result.kind == ExperienceKind.PROCESSING_RESULT
            and result.related_event_ids == (proposal_id,)
            and completed.get("status") == "completed"
            and completed.get("proposal_id") == proposal_id
            and isinstance(graph_result, dict)
            and graph_result.get("resolved_mentions")
            == annotation.graph_result.get("resolved_mentions")
        )

    def consult(self, claim: Relationship, evidence: Evidence) -> Evidence:
        """Either endpoint can cue a report. Count the original occurrence once."""
        nodes = self._hcg.get_nodes_batch([claim.source, claim.target])
        cues = [item[2] for node in nodes if (item := resolved_cue(node, node["uuid"]))]
        if not cues:
            return evidence
        votes: dict[str, bool] = {}
        for match in self._experiences.recall(torch.stack(cues)):
            event = match.experience
            if (
                event.source != "sophia"
                or event.role != "graph_bound_annotation"
                or event.kind != ExperienceKind.PROCESSING_RESULT
            ):
                continue
            try:
                annotation = GraphAnnotation.model_validate(event.content)
            except ValidationError:
                continue
            origin = annotation.proposal_event_id
            if origin == evidence.origin or origin in votes:
                continue
            sign = _position(annotation, claim)
            if sign is not None and self._original(event, annotation):
                votes[origin] = sign
        return replace(
            evidence,
            supporting=tuple(sorted(key for key, sign in votes.items() if sign)),
            opposing=tuple(sorted(key for key, sign in votes.items() if not sign)),
        )

    def deliver(self) -> None:
        """Retry only unacknowledged events, independently of current graph shape."""
        if not self._lock.acquire(blocking=False):
            return
        try:
            links = self._hcg.relationships
            # Page past unencodable entries so one failure cannot starve later work.
            cursor = None
            while batch := links.pending(self.life_id, after=cursor):
                receipts = []
                for change in batch:
                    try:
                        content, cues = _material(change)
                        experience = Experience(
                            life_id=self.life_id,
                            event_id=change.event_id,
                            conversation_id=change.event_id,
                            request_id=change.event_id,
                            source="sophia",
                            role="graph_maintenance",
                            kind=(
                                ExperienceKind.CORRECTION
                                if change.operation == "withdraw"
                                else ExperienceKind.PROCESSING_RESULT
                            ),
                            occurred_at=datetime.fromisoformat(change.occurred_at),
                            content_json=content,
                        )
                        receipts.append(self._experiences.admit(experience, cues))
                    except Exception:
                        logger.exception("Relationship event admission deferred")
                if receipts:
                    self._experiences.review_changes(receipts)
                    links.acknowledge(self.life_id, [r.event_id for r in receipts])
                cursor = batch[-1]
                if len(batch) < 64:
                    return
        finally:
            self._lock.release()
