"""Sophia -> Hermes name_cluster client (#505).

Sophia knows *that* a cluster's members belong together; this asks Hermes *what*
they are. Existing category labels travel along for naming consistency.
"""

from __future__ import annotations

import logging
import math
import random

import httpx
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

from sophia.maintenance.emergence_types import (
    EmergentCluster,
    Member,
    NameResult,
    TypeClusterResult,
)

logger = logging.getLogger(__name__)


def embed_name(
    name: str, *, hermes_url: str, token: str, timeout: float = 5.0
) -> tuple[list[float], str]:
    """Encode the node's own name with the provider used for Hermes proposals."""
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    TraceContextTextMapPropagator().inject(headers)
    response = httpx.post(
        f"{hermes_url.rstrip('/')}/embed_text",
        json={"text": name},
        headers=headers,
        timeout=httpx.Timeout(timeout),
    )
    response.raise_for_status()
    data = response.json()
    vector, model = data["embedding"], data["model"]
    if (
        not isinstance(model, str)
        or not model.strip()
        or model == "unknown"
        or not isinstance(vector, list)
        or not vector
        or type(data["dimension"]) is not int
        or data["dimension"] != len(vector)
        or not all(type(x) in (float, int) and math.isfinite(x) for x in vector)
        or not any(vector)
    ):
        raise ValueError("Invalid Hermes name embedding")
    return vector, model


def _sample_members(members: list[Member], max_members: int | None) -> list[Member]:
    """Down-sample a cluster's membership for the naming request.

    Naming only needs a representative handful; sending thousands of members is
    wasteful and can exceed Hermes' context. A deterministic seed keeps the
    sample stable across retries of the same cluster.
    """
    if not max_members or len(members) <= max_members:
        return members
    rng = random.Random(" ".join(sorted(m.uuid for m in members)))
    return rng.sample(members, max_members)


def name_cluster(
    cluster: EmergentCluster,
    *,
    candidates: list[str],
    hermes_url: str,
    token: str,
    timeout: float = 30.0,
    max_members: int | None = None,
) -> NameResult | None:
    """Ask Hermes to name what binds the cluster. Returns None on failure.

    When ``max_members`` is set, clusters larger than that are down-sampled to a
    representative subset before the request.
    """
    members = _sample_members(cluster.members, max_members)
    payload = {
        "members": [
            {
                "id": m.uuid,
                "name": m.name,
                "type": m.current_type,
                "hermes_type_hint": m.hermes_type_hint,
                "neighbors": m.neighbors,
            }
            for m in members
        ],
        "candidates": candidates,
    }
    url = f"{hermes_url.rstrip('/')}/name-cluster"
    headers = {"Authorization": f"Bearer {token}"}
    TraceContextTextMapPropagator().inject(headers)
    try:
        resp = httpx.post(
            url,
            json=payload,
            headers=headers,
            timeout=httpx.Timeout(timeout),
        )
        resp.raise_for_status()
        data = resp.json()
        removed = data.get("removed") or []
        parent = data.get("parent")
        return NameResult(
            label=data["label"],
            description=data.get("description", ""),
            confidence=float(data.get("confidence", 0.0)),
            removed=[str(r) for r in removed if r],
            parent=(
                str(parent).strip()
                if isinstance(parent, str) and parent.strip()
                else None
            ),
        )
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        logger.warning("name_cluster failed: %s", exc)
        return None


def type_cluster(
    cluster: EmergentCluster,
    *,
    hermes_url: str,
    token: str,
    timeout: float = 30.0,
    max_members: int | None = None,
) -> TypeClusterResult | None:
    """Ask Hermes v2 /type-cluster what type the cluster members are.

    Parallel to :func:`name_cluster`, but for the v2 typing tier: the catalog
    lives server-side, so no ``candidates`` are sent and members carry only
    id/name/hint/neighbors (no ``type``). Returns None on failure. When
    ``max_members`` is set, larger clusters are down-sampled first.
    """
    members = _sample_members(cluster.members, max_members)
    payload = {
        "members": [
            {
                "id": m.uuid,
                "name": m.name,
                "hermes_type_hint": m.hermes_type_hint,
                "neighbors": m.neighbors,
            }
            for m in members
        ],
    }
    base = hermes_url.rstrip("/")
    url = f"{base}/type-cluster"
    headers = {"Authorization": f"Bearer {token}"}
    TraceContextTextMapPropagator().inject(headers)
    try:
        resp = httpx.post(
            url,
            json=payload,
            headers=headers,
            timeout=httpx.Timeout(timeout),
        )
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict):
            logger.warning("type_cluster returned non-dict JSON: %r", data)
            return None
        # Hermes /type-cluster (#127) returns a FLAT verdict, not `groups`: a
        # single top-level `name` (the most-specific type binding the WHOLE
        # cluster), an optional `parent` (None => reuse the existing type named
        # `name`; set => mint `name` under this existing parent, which may be a
        # realm root), and `residual_ids` -- the members that don't fit, already
        # mapped back to caller ids by Hermes. There is no `chain`/`assign_to`:
        # the placement cascade asserts the full IS_A chain from name + parent.
        name = str(data.get("name") or "").strip()
        if not name:
            logger.warning("type_cluster returned no name; treating as failure")
            return None
        parent_raw = data.get("parent")
        # parent may be JSON null (reuse) or a name; a whitespace-only or
        # non-string value collapses to None rather than a bogus parent name
        # (do NOT str() a non-string -- 123 must not become the parent "123").
        parent: str | None = (
            parent_raw.strip() or None if isinstance(parent_raw, str) else None
        )
        residual = data.get("residual_ids")
        if not isinstance(residual, list):
            # A non-list residual_ids (string/int from a serialisation glitch)
            # would iterate char-by-char or raise; treat anything non-list as none.
            residual = []
        return TypeClusterResult(
            name=name,
            parent=parent,
            residual_ids=[str(r) for r in residual if r],
        )
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        logger.warning("type_cluster failed: %s", exc)
        return None
