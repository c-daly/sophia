"""Binding a configured name to one ordinary memory and one connection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

BODY_PREFIX = "body:"


def body_life_id(body_id: str) -> str:
    """Keep spelling and case exact. Renaming a body requires an explicit migration."""
    if (
        not isinstance(body_id, str)
        or not body_id
        or not body_id.isprintable()
        or body_id != body_id.strip()
    ):
        raise ValueError("invalid body_id")
    return BODY_PREFIX + body_id


@dataclass(frozen=True)
class BodyIdentity:
    body_id: str | None
    session_id: str

    @classmethod
    def bind(cls, manifest: dict[str, Any], life_id: str) -> BodyIdentity:
        session = manifest.get("entity_id")
        if not isinstance(session, str) or not session.strip():
            raise ValueError("missing body session")
        if "body_id" in manifest:
            if body_life_id(manifest["body_id"]) != life_id:
                raise ValueError("body_id disagrees with memory owner")
        elif life_id.startswith(BODY_PREFIX):
            raise ValueError("body_id required for persistent body memory")
        return cls(manifest.get("body_id"), session)

    def check(self, message: dict[str, Any]) -> None:
        """Check optional response echoes as well as the lease before dispatch."""
        if (
            message.get("entity_id", self.session_id) != self.session_id
            or message.get("body_id", self.body_id) != self.body_id
        ):
            raise ValueError("body identity or session changed")
