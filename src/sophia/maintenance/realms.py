"""Shared realm/root vocabulary for the positional typing layer.

Single source of truth for the two fixed sets the typing layer keys on, so the
ingest, emergence, rollup, placement, and snapshot-publish paths agree:

- ``GRAFTABLE_REALMS`` -- the domain roots a new type may be grafted under. These
  are the only valid closed-world parents the naming LLM may pick; they must
  always be present in the published catalog, even on a cold graph where they
  have no members yet.
- ``STRUCTURAL_ROOTS`` -- the scaffolding above the domain roots. Never graftable
  parents and never published to the catalog.
"""

from __future__ import annotations

GRAFTABLE_REALMS = frozenset({"entity", "concept", "process"})
STRUCTURAL_ROOTS = frozenset({"node", "root"})


def is_domain_name(name: object) -> bool:
    """A content type may be indexed and grouped. System names stay structural."""
    if not isinstance(name, str):
        return False
    key = name.strip().lower()
    return bool(
        key
        and key not in STRUCTURAL_ROOTS
        and key not in GRAFTABLE_REALMS
        and key != "cognition"
        and not key.startswith(("_", "reserved_"))
    )
