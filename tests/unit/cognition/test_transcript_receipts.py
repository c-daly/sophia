"""Conversation pages verify each receipt against its own journal entry."""

from unittest.mock import Mock
import pytest

from sophia.cognition.experience_store import (
    CorruptExperienceStore,
    Neo4jExperienceStore,
    chunk_manifest,
)

pytestmark = pytest.mark.unit


def records(count):
    return [
        dict(
            sequence=i,
            event_id=str(i),
            conversation_id="chat",
            **chunk_manifest(b"utterance", "payload"),
            **chunk_manifest(str(i).encode(), "receipt"),
        )
        for i in range(1, count + 1)
    ]


def chunks(query, *, life, keys, limit):
    assert life == "active" and limit == len(keys) + 1 and "kind:'receipt'" in query
    return [
        dict(key=key, position=0, data=key.split(":")[1].encode())
        for key in reversed(keys)
    ]


def test_full_page_uses_bounded_queries_and_preserves_order():
    store = Neo4jExperienceStore(Mock())
    tx = Mock()
    tx.run.side_effect = chunks
    result = list(store._conversation_records(tx, "active", records(100), 101, 100))
    assert [x.receipt for x in result] == [str(i).encode() for i in range(1, 101)]
    assert tx.run.call_count == 7
    assert max(c.kwargs["limit"] for c in tx.run.call_args_list) == 16


@pytest.mark.parametrize(
    "damage",
    [
        "missing",
        "duplicate",
        "out_of_place",
        "truncated",
        "swapped",
        "wrong_key",
        "manifest",
    ],
)
def test_damaged_receipt_invalidates_the_page(damage):
    entries = records(2)
    rows = chunks(
        "kind:'receipt'", life="active", keys=["journal:1", "journal:2"], limit=3
    )
    if damage == "missing":
        rows.pop()
    elif damage == "duplicate":
        rows.append(rows[0])
    elif damage == "out_of_place":
        rows[0]["position"] = 1
    elif damage == "truncated":
        rows[0]["data"] = b""
    elif damage == "swapped":
        rows[0]["data"], rows[1]["data"] = rows[1]["data"], rows[0]["data"]
    elif damage == "wrong_key":
        rows[0]["key"] = "journal:3"
    else:
        entries[0].pop("receipt_size")
    tx = Mock()
    tx.run.return_value = rows
    with pytest.raises(CorruptExperienceStore):
        list(
            Neo4jExperienceStore(Mock())._conversation_records(
                tx, "active", entries, 2, 2
            )
        )
