"""Reconsider exact memberships implicated by a structural relation.

A part and a whole can both be machines. Their relation is a reason to
review a shared classification, never sufficient grounds for eviction.
"""

from __future__ import annotations

import logging
from typing import Any

from sophia.hcg_client.confidence import QUALIFIERS
from sophia.hcg_client.relationships import Evidence, Relationship, StaleRelationship
from sophia.maintenance import changes
from sophia.maintenance.realms import is_domain_name

logger = logging.getLogger(__name__)

_BIG = 100000

# Existing discovery hints. Their presence alone carries no confidence vote.
_ANTILINK = frozenset(
    {
        "PART_OF",
        "HAS_PART",
        "ATTACHED_TO",
        "CONTAINS",
        "COVERS",
        "PRODUCES",
        "DROPS",
        "FORMS",
        "EMITTED_BY",
        "DISPENSES",
        "CARRIES",
        "GATHERS",
        "DELIVERED_TO",
        "DISPENSED_INTO",
        "HARVESTS",
        "HAULS",
        "DRAGS",
        "ABSORBS",
        "ACCUMULATES",
        "USES",
    }
)

# Endpoint that describes the part or product for this discovery pass.
_REVIEW_SOURCE = frozenset({"PART_OF", "ATTACHED_TO"})


class TypeCorrectionHandler:
    """Review each implicated edge in isolation, preserving other memberships."""

    def __init__(self, *, config: Any, hcg: Any, event_bus: Any = None) -> None:
        self._hcg = hcg

    def run(self) -> None:
        edges = [
            e
            for e in self._hcg.list_all_edges(limit=_BIG)
            if e.get("relation") in _ANTILINK
            and e.get("id")
            and e.get("source")
            and e.get("target")
            and e["source"] != e["target"]
        ]
        if not edges:
            return
        endpoints = {e[field] for e in edges for field in ("source", "target")}
        parents = self._hcg.get_is_a_edges(sorted(endpoints))
        pairs = [
            (edge, parent)
            for edge in edges
            for parent in sorted(
                parents.get(edge["source"], {}).keys()
                & parents.get(edge["target"], {}).keys()
            )
        ]
        if not pairs:
            return
        candidates = {
            row["uuid"]
            for row in self._hcg.get_nodes_batch(
                sorted({parent for _, parent in pairs})
            )
            if is_domain_name(row.get("name"))
        }
        for edge, parent in pairs:
            if parent not in candidates:
                continue
            try:
                self._review(edge, parent, parents)
            except StaleRelationship:
                logger.info("type_correction: evidence changed during review")

    def _review(
        self,
        edge: dict[str, Any],
        parent: str,
        parents: dict[str, dict[str, str | None]],
    ) -> None:
        source, relation, target = edge["source"], edge["relation"], edge["target"]
        subject, other = (
            (source, target) if relation in _REVIEW_SOURCE else (target, source)
        )
        claim = Relationship(subject, "IS_A", parent)
        links = self._hcg.relationships
        membership = links.read(claim)
        peer = links.read(Relationship(other, "IS_A", parent))
        trigger = links.read(Relationship.of(edge))
        if any(
            not current or current.get("withdrawn") or current.get("id") != key
            for current, key in (
                (membership, parents[subject][parent]),
                (peer, parents[other][parent]),
                (trigger, edge["id"]),
            )
        ):
            return
        if not trigger or not peer or not membership:
            return
        props = trigger.get("properties") or {}
        if (
            props.get("assertion", "affirmed") != "affirmed"
            or props.get("derivation") == "imagined"
            or QUALIFIERS.intersection(props)
            or links.has_origin(membership["id"], edge["id"])
        ):
            return
        reason = Evidence(
            "structural_review",
            origin=edge["id"],
            trigger=(source, relation, target, edge["id"]),
        )
        links.apply(
            claim,
            "challenge",
            changes.consult(claim, reason),
            expected=membership,
            prerequisites=(trigger, peer),
            life_id=changes.life_id(),
        )


def build_type_correction_handler(
    *, config: Any, hcg: Any, event_bus: Any = None
) -> Any:
    """Register a graph-only correction pass with optional AM evidence."""
    handler = TypeCorrectionHandler(config=config, hcg=hcg, event_bus=event_bus)
    return lambda **_kw: handler.run()
