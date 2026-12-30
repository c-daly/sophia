"""Separate cognitive material from structured delivery and database references."""

from __future__ import annotations

from collections.abc import Mapping
import json
import re
from typing import Any, cast

import torch
from cliste.codecs.text import utf8_vectors
from cliste.core.vsa import bundle
from pydantic import JsonValue

# These fields carry references even when their names lack an ID suffix.
_REFERENCES = frozenset(
    {
        "id",
        "ids",
        "uuid",
        "uuids",
        "ref",
        "refs",
        "digest",
        "checksum",
        "generation",
        "supersedes",
        "cliste_bindings",
        "__sophia_binding_lock",
        "experience_delivery",
        "sequence",
        "sha256",
        "embedding_reference",
        "user_generation",
        "experience_generation",
        "decision_key",
        "delivery_key",
        "idempotency_key",
    }
)


def _is_reference(key: str) -> bool:
    """Match structured infrastructure fields, leaving spoken or written text intact."""
    name = key.lower()
    return (
        name in _REFERENCES
        or name.endswith(
            (
                "_id",
                "_ids",
                "_uuid",
                "_uuids",
                "_digest",
                "_checksum",
                "_ref",
                "_refs",
                "_sequence",
                "_sha256",
            )
        )
        or key.endswith(("Id", "Ids", "ID", "IDs", "Uuid", "UUID", "GUID"))
    )


def _detached(key: str, parent: dict[str, JsonValue]) -> bool:
    if _is_reference(key):
        return True
    # The two-source provider record carries independent cache generations.
    # Earlier graph-only records must reconstruct their original material.
    if (
        key in {"context_generation", "am_context_generation"}
        and "am_context_read_status" in parent
    ):
        return True
    # Edge endpoints are storage references. Preserve ordinary uses of "source".
    if key in ("source", "target") and "relation" in parent and "target" in parent:
        return True
    # These provenance sentences interpolate event/record IDs in rendered form.
    if key == "attribution" and "support_refs" in parent:
        return True
    # Body decisions carry supporting event IDs here.
    if key in ("events", "origins") and isinstance(events := parent[key], list):
        return all(isinstance(event, str) for event in events)
    return False


def separate(
    value: JsonValue, *, retain_generation: bool = False
) -> tuple[JsonValue, list[JsonValue]]:
    """Keep omitted fields and their paths outside the state for lossless readback."""
    omitted: list[JsonValue] = []

    def visit(item: JsonValue, path: list[JsonValue]) -> JsonValue:
        if isinstance(item, dict):
            result: dict[str, JsonValue] = {}
            for key, child in item.items():
                # Only the historical content-v2 journal included this field.
                if _detached(key, item) and not (
                    retain_generation and key == "experience_generation"
                ):
                    omitted.append([path, key, child])
                else:
                    result[key] = visit(child, [*path, key])
            return result
        if isinstance(item, list):
            return [visit(child, [*path, i]) for i, child in enumerate(item)]
        return item

    return visit(value, []), omitted


def restore(content: Any, omitted: list[Any]) -> None:
    """Rejoin bookkeeping only after decoding the retained cognitive material."""
    for path, key, value in omitted:
        target = content
        for part in path:
            target = target[part]
        if not isinstance(target, dict) or key in target:
            raise ValueError("invalid detached experience field")
        target[key] = value


def content_cue(content: Mapping[str, Any], width: int) -> torch.Tensor:
    """Represent ordered text chunks as one cue, preserving each chunk's position."""
    material, _ = separate(dict(content))
    text = json.dumps(
        material,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    rows: torch.Tensor = utf8_vectors(text, dim=width)
    if len(rows) == 1:
        return rows[0]
    return cast(
        torch.Tensor, bundle(torch.stack([row.roll(i) for i, row in enumerate(rows)]))
    )


# 32 complex64 rows at width 2048 cost 512 KiB per utterance. The complete
# utterance is independently encoded as material, even when this budget fills.
MAX_TEXT_CUES = 32
TEXT_CUE_CODEC = "text-regions-v2"


def text_cues(text: str, width: int, *, codec: str = TEXT_CUE_CODEC) -> torch.Tensor:
    """Encode distinct local regions for independent recall alongside the lossless whole.

    These are literal text cues. Preserve the original spelling, order and
    repetition in the material. Only the local boundary normalizes case.
    """
    if codec == "text-regions-v1":
        # Earlier experimental journals require their exact original members.
        regions = dict.fromkeys(re.findall(r"\w+|[^\w\s]", text.casefold()))
        if not regions:
            regions[text] = None
    elif codec == TEXT_CUE_CODEC:
        regions = {}
        for match in re.finditer(r"\w+|[^\w\s]", text.casefold()):
            # Bound a single unbroken token's temporary encoding too.
            regions[match.group()[:128]] = None
            if len(regions) == MAX_TEXT_CUES:
                break
        if not regions:
            regions[text[:128]] = None
    else:
        raise ValueError("unknown local text cue codec")
    return torch.stack([content_cue({"text": part}, width) for part in regions])
