"""Ground directed reports in canonical user occurrences and unambiguous mentions."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from logos_events.language import user_observation_id, user_proposal_id

from sophia.hcg_client.confidence import QUALIFIERS
from sophia.hcg_client.relationships import Relationship


def report_origin(proposal: dict, processing_id: str | None) -> str | None:
    """Only a canonical user proposal can spend its observation's single vote."""
    if processing_id is None or proposal.get("source_service") != "hermes":
        return None
    metadata = proposal.get("metadata") or {}
    if not isinstance(metadata, dict):
        return None
    delivery = metadata.get("experience_delivery") or {}
    if not isinstance(delivery, dict):
        return None
    conversation, request = delivery.get("conversation_id"), delivery.get("request_id")
    if (
        proposal.get("query") is not None
        or "language_intent" in metadata
        or delivery.get("role") != "user"
        or delivery.get("kind") != "proposal"
        or not isinstance(conversation, str)
        or not conversation
        or not isinstance(request, str)
        or not request
        or proposal.get("correlation_id") != request
        or delivery.get("event_id") != processing_id
        or proposal.get("proposal_id") != processing_id
        or processing_id != user_proposal_id(conversation, request)
        or delivery.get("related_event_ids")
        != [user_observation_id(conversation, request)]
    ):
        return None
    return conversation


def reported_claim(edge: dict) -> bool | None:
    """A denial concerns the same directed claim. Qualifiers need more context."""
    props = edge.get("properties") or {}
    if not isinstance(props, dict) or QUALIFIERS.intersection(props):
        return None
    if props.get("assertion") == "affirmed":
        return True
    if props.get("assertion") == "denied":
        return False
    return None


def resolved_names(mentions: Iterable[dict[str, Any]]) -> dict[str, str]:
    by_name: dict[str, set[str]] = {}
    for item in mentions:
        name, key = item.get("name"), item.get("node_uuid")
        if isinstance(name, str) and name and isinstance(key, str) and key:
            by_name.setdefault(name, set()).add(key)
    return {name: next(iter(ids)) for name, ids in by_name.items() if len(ids) == 1}


def resolve(edge: Mapping[str, Any], names: Mapping[str, str]) -> Relationship | None:
    left, right = edge.get("source_name"), edge.get("target_name")
    if not isinstance(left, str) or not isinstance(right, str):
        return None
    source, target = names.get(left), names.get(right)
    relation = edge.get("relation", "RELATED_TO")
    if (
        not source
        or not target
        or not isinstance(relation, str)
        or not relation.strip()
    ):
        return None
    return Relationship(source, relation, target)
