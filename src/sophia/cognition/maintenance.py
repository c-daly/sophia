"""Bring confirmed graph changes into Sophia's existing Associative Memory."""

from __future__ import annotations

import logging
from typing import Any
from uuid import NAMESPACE_URL, uuid5

import torch
from pydantic import JsonValue

from sophia.cognition.experience import (
    WIDTH,
    Experience,
    ExperienceKind,
    canonical_json,
)
from sophia.cognition.experience_content import text_cues
from sophia.cognition.experience_service import ExperienceCoordinator
from sophia.cognition.graph_bindings import resolved_cue
from sophia.maintenance.changes import MembershipChange

logger = logging.getLogger(__name__)


def _participants(change: MembershipChange) -> list[str]:
    nodes = [change.child, change.parent]
    if change.previous:
        nodes.append(change.previous)
    if change.trigger:
        source, _, target, _ = change.trigger
        nodes.extend((source, target))
    return list(dict.fromkeys(nodes))


def _material(
    change: MembershipChange, nodes: dict[str, dict]
) -> tuple[str, torch.Tensor] | None:
    descriptions: dict[str, JsonValue] = {}
    names: list[str] = []
    cues = []
    for key in _participants(change):
        resolved = resolved_cue(nodes.get(key, {}), key)
        if resolved is None:
            return None
        name, node_type, cue = resolved
        descriptions[key] = {"name": name, "type": node_type, "node_uuid": key}
        names.append(name)
        cues.append(cue)
    content: dict[str, JsonValue] = {
        "relation": "IS_A",
        "subject": descriptions[change.child],
        "after": descriptions[change.parent],
        "edge_uuid": change.edge,
    }
    if change.previous:
        content["before"] = descriptions[change.previous]
    if change.trigger:
        source, relation, target, edge = change.trigger
        content["trigger"] = {
            "subject": descriptions[source],
            "relation": relation,
            "object": descriptions[target],
            "edge_uuid": edge,
        }
    # The same cues as a graph query and a later utterance. Storage keys
    # stay in provenance, including those nested in the triggering relation.
    return canonical_json(content), torch.cat(
        [torch.stack(cues), text_cues(" ".join(names), WIDTH)]
    )


class MembershipReview:
    """Process final, still-current membership edges after a maintenance pass."""

    def __init__(self, hcg: Any, experiences: ExperienceCoordinator):
        self._hcg = hcg
        self._experiences = experiences

    def __call__(self, changes: list[MembershipChange]) -> None:
        final = {change.child: change for change in changes}
        keys = dict.fromkeys(
            key for change in final.values() for key in _participants(change)
        )
        nodes = {node["uuid"]: node for node in self._hcg.get_nodes_batch(list(keys))}
        current = self._hcg.get_unique_is_a_edges(list(final))
        receipts = []
        for change in final.values():
            if current.get(change.child) != (change.parent, change.edge):
                continue
            material = _material(change, nodes)
            if material is None:
                continue
            content, cues = material
            event = str(uuid5(NAMESPACE_URL, f"sophia:maintenance:{change.edge}"))
            experience = Experience(
                life_id=self._experiences.life_id,
                event_id=event,
                conversation_id=event,
                request_id=event,
                source="sophia",
                role="graph_maintenance",
                kind=(
                    ExperienceKind.CORRECTION
                    if change.previous
                    else ExperienceKind.PROCESSING_RESULT
                ),
                occurred_at=change.occurred_at,
                content_json=content,
            )
            receipts.append(self._experiences.admit(experience, cues))
        grouped = self._experiences.review_changes(receipts) if receipts else 0
        logger.info(
            "AM reviewed %d of %d final placements, %d with recurring groups",
            len(receipts),
            len(final),
            grouped,
        )
