"""Placement adds direct IS_A links. Only an explicit, verified link can retire.

The node's base type is independent of its memberships. Ancestry comes from
all current paths. No placement touches siblings or rewrites descendants.
"""

from __future__ import annotations

import logging
from typing import Any

from sophia.hcg_client.relationships import Evidence, HierarchyCycle, Relationship
from sophia.maintenance import changes
from sophia.maintenance.realms import GRAFTABLE_REALMS as _GRAFTABLE_REALMS

logger = logging.getLogger(__name__)

# Bare names the content engine may never graft under (DESIGN sec 6 guard set,
# identical to the sec 7 catalog exclusion). ``entity`` / ``concept`` /
# ``process`` are deliberately NOT here -- they are graftable realms, not
# protected.
_PROTECTED_NAMES = frozenset({"root", "node", "cognition"})

# The traceability tags every IS_A edge this module writes must carry, proving
# placement was parent-driven (DESIGN sec 6). Callers
# validate their ``placed_by`` against this set.
PLACED_BY_REASONS = frozenset({"parent_resolution", "name_reuse", "root_fallback"})


def resolve_parent(
    parent_name: str,
    *,
    uuid_by_name: dict[str, str],
    hcg: Any,
    realm: str | None = None,
) -> str | None:
    """Resolve a Hermes-suggested graft-parent NAME to a real type uuid, or None.

    Closed-world and fail-closed: an empty, protected/reserved, unknown, or
    non-domain-rooted name returns ``None`` -- the caller then mints under the
    realm root. The parent suggestion is validated, never trusted blindly
    (DESIGN sec 6).

    When ``realm`` is given (the draining cluster realm), the reused type must
    root in that SAME realm; a cross-realm name collision in the flat
    ``uuid_by_name`` catalog is rejected so entity content never grafts under a
    same-named concept/process type (DESIGN sec 3). ``realm=None`` (default)
    skips the check, keeping callers that do not know the realm unchanged.
    """
    target = (parent_name or "").strip().lower()
    if not target:
        return None
    # Protected / reserved targets: deflect-and-record (log + None). Both the
    # bare and the `_`-prefixed reserved namespaces are rejected so the guard
    # holds across the bare->underscore reseed transition (live graph has bare
    # `cognition` / `reserved_*` now, `_cognition` / `_reserved_*` after).
    if (
        target in _PROTECTED_NAMES
        or target.startswith("_")
        or target.startswith("reserved_")
    ):
        logger.info("placement: rejected protected/reserved parent %r", target)
        return None
    # Names resolve only via the supplied map -- never a fabricated slug. An
    # absent name -> closed-world None.
    uuid = uuid_by_name.get(target)
    if not uuid:
        return None
    try:
        node = hcg.get_node(uuid)
    except Exception:
        logger.exception("placement: resolve_parent get_node failed for %s", uuid)
        return None
    if not node:
        return None
    # Domain-rootedness guard: the resolved type must be a graftable realm root
    # OR have one in its ancestry, computed by WALKING IS_A edges upward (never
    # by reading a forbidden `ancestors` property). This stops a domain super
    # from grafting into the `cognition` subtree or onto bare structure.
    resolved_realm = _walk_to_realm(uuid, hcg=hcg)
    if resolved_realm is None:
        return None
    # Cross-realm guard: the flat name->uuid catalog can collide a same-named
    # type across realms. When the caller knows the cluster realm, the reused
    # type must root in that SAME realm -- otherwise grafting crosses realms and
    # breaks IS_A uniformity (DESIGN sec 3). Reuse the realm already walked above;
    # never walk twice.
    if realm is not None and resolved_realm != realm:
        logger.info(
            "placement: rejected cross-realm parent %r (realm %s != cluster %s)",
            target,
            resolved_realm,
            realm,
        )
        return None
    return uuid


def realm_of(uuid: str, *, hcg: Any) -> str | None:
    """Return the graftable-realm root name (entity/concept/process) that ``uuid``
    sits under, by walking IS_A edges upward; ``None`` if the chain reaches no
    realm.
    """
    return _walk_to_realm(uuid, hcg=hcg)


def reparent(
    child_uuid: str,
    new_parent_uuid: str,
    *,
    hcg: Any,
    children_of: dict[str, list[str]],
    placed_by: str,
    parking_root: str | None = None,
) -> str | None:
    """Assert a membership. Only retire the caller's provisional parking edge."""
    if placed_by not in PLACED_BY_REASONS:
        raise ValueError(f"invalid placed_by: {placed_by!r}")
    if child_uuid == new_parent_uuid:
        return None
    if creates_cycle(child_uuid, new_parent_uuid, children_of):
        record_ambiguous(child_uuid, new_parent_uuid, hcg=hcg)
        return None

    claim = Relationship(child_uuid, "IS_A", new_parent_uuid)
    try:
        prior = hcg.relationships.read(claim)
        if prior and prior.get("withdrawn"):
            return None
        parked = parking_edge(hcg, claim, parking_root)
        evidence = changes.consult(claim, Evidence(placed_by))
        result = hcg.relationships.apply(
            claim,
            "assert",
            evidence,
            properties={"placed_by": placed_by},
            replace=parked,
            life_id=changes.life_id(),
        )
    except HierarchyCycle:
        record_ambiguous(child_uuid, new_parent_uuid, hcg=hcg)
        return None
    if result.retired_parent:
        previous = children_of.get(result.retired_parent, [])
        if child_uuid in previous:
            previous.remove(child_uuid)
    current = children_of.setdefault(new_parent_uuid, [])
    if child_uuid not in current:
        current.append(child_uuid)
    return str(result.edge)


def parking_edge(
    hcg: Any, claim: Relationship, root: str | None
) -> dict[str, Any] | None:
    """A directly reported realm membership must survive refinement too."""
    if not root or root == claim.target:
        return None
    parked = hcg.relationships.read(Relationship(claim.source, "IS_A", root))
    if not parked or parked.get("withdrawn"):
        return None
    props = parked.get("properties") or {}
    if (
        props.get("placed_by") != "root_fallback"
        or props.get("confidence_prior") is not None
    ):
        return None
    return dict(parked)


def attach(
    child_uuid: str,
    parent_uuid: str,
    *,
    hcg: Any,
    children_of: dict[str, list[str]],
    placed_by: str,
    edge_uuid: str | None = None,
    strict_initial: bool = False,
) -> str | None:
    """An ingestion retry retains all existing memberships and adds no new root."""
    if not strict_initial and placed_by != "root_fallback":
        return reparent(
            child_uuid,
            parent_uuid,
            hcg=hcg,
            children_of=children_of,
            placed_by=placed_by,
        )
    if child_uuid == parent_uuid or creates_cycle(child_uuid, parent_uuid, children_of):
        raise ValueError("initial realm placement would create a cycle")
    if placed_by != "root_fallback":
        raise ValueError("initial placement requires a realm root")
    parents = _initial_memberships(hcg, child_uuid)
    if parents:
        return parents.get(parent_uuid) or (
            next(iter(parents.values())) if len(parents) == 1 else None
        )
    # New, just-allocated leaf. The caller's proposal transaction also stores
    # the deterministic edge identity and verifies the write before commit.
    added = hcg.add_edge(
        child_uuid,
        parent_uuid,
        "IS_A",
        edge_uuid=edge_uuid,
        properties={"placed_by": placed_by},
    )
    if strict_initial and (
        not added or _initial_memberships(hcg, child_uuid).get(parent_uuid) != added
    ):
        raise RuntimeError("initial realm placement was not persisted")
    return str(added)


def _initial_memberships(hcg: Any, child: str) -> dict[str, str]:
    parents = {}
    for edge in hcg.query_edges_from(child):
        if edge.get("relation") != "IS_A":
            continue
        target, key = edge.get("target"), edge.get("id")
        if not target or not key or target in parents:
            raise RuntimeError("incomplete or duplicate upward IS_A edge")
        parents[target] = key
    return parents


def repark(
    child_uuid: str,
    realm_root_uuid: str,
    *,
    hcg: Any,
    children_of: dict[str, list[str]],
) -> None:
    """Restore eligibility for discovery without withdrawing any named parent."""
    reparent(
        child_uuid,
        realm_root_uuid,
        hcg=hcg,
        children_of=children_of,
        placed_by="root_fallback",
    )


def creates_cycle(
    child_uuid: str,
    new_parent_uuid: str,
    children_of: dict[str, list[str]],
) -> bool:
    """True if ``new_parent_uuid`` already sits in the descendant subtree of
    ``child_uuid`` -- making it the parent would close an IS_A loop. Walks the
    live ``children_of`` adjacency with a visited guard so it terminates even if
    the adjacency is already corrupt.
    """
    stack = [child_uuid]
    seen: set[str] = set()
    while stack:
        node = stack.pop()
        if node == new_parent_uuid:
            return True
        if node in seen:
            continue
        seen.add(node)
        stack.extend(children_of.get(node, []))
    return False


def record_ambiguous(a_uuid: str, b_uuid: str, *, hcg: Any) -> None:
    """Keep a cycle proposal for review without modifying either branch."""
    lo, hi = sorted((a_uuid, b_uuid))
    try:
        claim = Relationship(lo, "AMBIGUOUS_SUBSUMPTION", hi)
        hcg.relationships.apply(
            claim,
            "assert",
            changes.consult(claim, Evidence("is_a_cycle")),
            life_id=changes.life_id(),
            bidirectional=True,
            properties={"reason": "is_a_cycle", "detected_by": "placement"},
        )
        logger.info(
            "placement: ambiguous subsumption recorded %s <-> %s",
            lo,
            hi,
        )
    except Exception:
        logger.exception(
            "placement: failed to record ambiguity %s <-> %s", a_uuid, b_uuid
        )


def _walk_to_realm(uuid: str, *, hcg: Any) -> str | None:
    """Return a realm only when every upward branch leads to that realm.

    Track the active path independently of completed nodes so a shared
    grandparent is visited once and a cyclic or dangling branch fails closed.
    """
    realms: set[str] = set()
    complete: set[str] = set()
    path: set[str] = set()
    stack = [(uuid, False)]
    try:
        while stack:
            key, leaving = stack.pop()
            if leaving:
                path.remove(key)
                complete.add(key)
                continue
            if key in complete:
                continue
            if not key or key in path:
                return None
            node = hcg.get_node(key)
            if not node:
                return None
            name = str(node.get("name") or "").strip().lower()
            if name in _GRAFTABLE_REALMS:
                realms.add(name)
                complete.add(key)
                continue
            parents = [
                edge.get("target")
                for edge in hcg.query_edges_from(key)
                if edge.get("relation") == "IS_A"
            ]
            if not parents or not all(parents):
                return None
            path.add(key)
            stack.append((key, True))
            stack.extend((parent, False) for parent in parents)
    except Exception:
        logger.exception("placement: failed to resolve realm")
        return None
    return next(iter(realms)) if len(realms) == 1 else None
