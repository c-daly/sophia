"""Real Neo4j durability checks on an explicitly marked disposable database."""

from concurrent.futures import ThreadPoolExecutor
import asyncio
from datetime import datetime, timedelta, timezone
import hashlib
import importlib
import os
from threading import Barrier, Event
from time import monotonic, sleep
from types import SimpleNamespace

import pytest
import torch

from sophia.cognition import experience_store
from sophia.cognition.continuing_memory import ContinuingMemory, journal_metadata
from sophia.cognition.experience import (
    Experience,
    ExperienceDecoder,
    ExperienceEncoder,
    ExperienceKind,
    canonical_json,
)
from sophia.cognition.experience_store import (
    Checkpoint,
    CorruptExperienceStore,
    JournalConflictError,
    JournalEntry,
    JournalMetadata,
    Neo4jExperienceStore,
    OwnershipError,
    StoreState,
)

pytestmark = pytest.mark.integration


def test_reliability_report_replays_judgments_across_restart(isolated_life):
    from sophia.cognition.experience_service import ExperienceCoordinator
    from sophia.cognition.goal_evaluation import JudgmentHistory
    from sophia.cognition.reliability_report import report

    driver, life = isolated_life
    store = Neo4jExperienceStore(driver)
    context = ({"before": True}, {"on": True}, {"action": "switch"})
    for index in range(2):
        owner = ContinuingMemory(store, life)
        try:
            observer = JudgmentHistory(
                ExperienceCoordinator(owner, ExperienceEncoder(), ExperienceDecoder())
            )
            decision = observer.judge(*context)
            assert decision.shadow is None
            assert decision.feedback_ref.count == index
            # Hold the first reply stable, then test the forecast on a reversal.
            result = decision.reply == 1 if index == 0 else decision.reply != 1
            observer.review(decision, {"on": result}, execution_id=str(index))
            during = report(store, life)
            assert during["high_watermark"] == index + 1
            assert during["actions"]["replayed"] == index + 1
            assert during["actions"]["abstained"] == 1
            assert during["actions"]["wrong"] == index
        finally:
            owner.close()
        assert report(store, life) == during


def test_graph_challenge_is_recalled_after_restart(isolated_life):
    from sophia.api.app import _build_maintenance_handlers
    from sophia.cognition.experience_content import text_cues
    from sophia.cognition.experience_service import ExperienceCoordinator
    from sophia.cognition.maintenance import RelationshipReview
    from sophia.hcg_client import HCGClient
    from sophia.maintenance.config import MaintenanceConfig

    driver, life = isolated_life
    hcg = HCGClient(
        neo4j_uri=os.environ["SOPHIA_EXPERIENCE_TEST_URI"],
        neo4j_username=os.environ["SOPHIA_EXPERIENCE_TEST_USER"],
        neo4j_password=os.environ["SOPHIA_EXPERIENCE_TEST_PASSWORD"],
    )
    nodes = []
    try:
        for name in ("entity", "marine mammal", "narwhal", "tusk"):
            nodes.append(hcg.add_node(name, "entity", source="test"))
        root, parent, animal, part = nodes
        hcg.add_edge(parent, root, "IS_A")
        hcg.add_edge(animal, parent, "IS_A")
        hcg.add_edge(part, parent, "IS_A")
        hcg.add_edge(part, animal, "PART_OF")
        memory = ContinuingMemory(Neo4jExperienceStore(driver), life)
        try:
            service = ExperienceCoordinator(
                memory, ExperienceEncoder(), ExperienceDecoder()
            )
            handler = _build_maintenance_handlers(
                MaintenanceConfig(),
                hcg,
                lambda: pytest.fail("Milvus"),
                None,
                "",
                review=RelationshipReview(hcg, service),
            )["type_correction"]
            handler()
            handler()
            assert hcg.get_unique_is_a_parents([part, animal]) == {
                part: parent,
                animal: parent,
            }
            assert memory.sequence == 1
        finally:
            memory.close()
        memory = ContinuingMemory(Neo4jExperienceStore(driver), life)
        try:
            service = ExperienceCoordinator(
                memory, ExperienceEncoder(), ExperienceDecoder()
            )
            (result,) = service.recall(text_cues("tusk", 2048))
            assert result.experience.kind == ExperienceKind.PROCESSING_RESULT
            assert result.experience.content["operation"] == "challenge"
            assert result.experience.content["trigger"]["object"]["name"] == "narwhal"
            assert result.experience.content["object"]["node_uuid"] == parent
            assert not service.recall(text_cues("orchid", 2048))
        finally:
            memory.close()
    finally:
        for node in reversed(nodes):
            hcg.delete_node(node)
        hcg.close()


def test_conversation_and_pending_action_pages_use_completion_watermark(isolated_life):
    driver, life = isolated_life
    store = Neo4jExperienceStore(driver)
    store.claim(life, "owner")
    now = datetime.now(timezone.utc).isoformat()

    def metadata(conversation, role, kind, source="hermes", related=()):
        return JournalMetadata(
            conversation_id=conversation,
            request_id="fixture-request",
            experience_kind=kind,
            source=source,
            role=role,
            occurred_at=now,
            produced_at=None,
            related_event_ids=related,
        )

    def append(event_id, index, *, complete=True):
        entry = store.append(life, "owner", event_id, event_id.encode(), index)
        if complete:
            store.complete(life, "owner", entry.sequence, b"fixture-receipt")
        return entry.sequence

    other = append("other", metadata("elsewhere", "user", "observation"))
    first = append(
        "action-one",
        metadata("fixture", "followup_communication", "inference", "sophia"),
    )
    legacy = append("legacy", None)
    second = append(
        "action-two",
        metadata("fixture", "followup_communication", "inference", "sophia"),
    )
    foreground = append("foreground", metadata("fixture", "assistant", "output"))
    pending = append(
        "followup-output:action-one",
        metadata("fixture", "assistant", "output", related=("action-one",)),
        complete=False,
    )
    assert (other, first, legacy, second, foreground, pending) == (1, 2, 3, 4, 5, 6)
    page = store.inspect_pending_followups(life, limit=1)
    assert page.high_watermark == foreground and page.next_sequence == first
    assert [record.event_id for record in page.records] == ["action-one"]
    page = store.inspect_pending_followups(life, after_sequence=first, limit=1)
    assert page.next_sequence is None
    assert [record.event_id for record in page.records] == ["action-two"]

    page = store.inspect_conversation_messages(life, "fixture", limit=1)
    assert page.high_watermark == foreground and page.next_sequence == legacy
    assert [record.event_id for record in page.records] == ["legacy"]
    page = store.inspect_conversation_messages(
        life, "fixture", after_sequence=legacy, limit=1
    )
    assert page.high_watermark == foreground and page.next_sequence is None
    assert [record.event_id for record in page.records] == ["foreground"]
    with pytest.raises(ValueError, match="completed history"):
        store.inspect_conversation_messages(life, "fixture", after_sequence=pending)

    store.complete(life, "owner", pending, b"fixture-receipt")
    page = store.inspect_pending_followups(life)
    assert page.high_watermark == pending and page.next_sequence is None
    assert [record.event_id for record in page.records] == ["action-two"]
    page = store.inspect_conversation_messages(
        life, "fixture", after_sequence=foreground
    )
    assert page.high_watermark == pending and page.next_sequence is None
    assert [record.event_id for record in page.records] == [
        "followup-output:action-one"
    ]
    store.release(life, "owner")


def test_conversation_batches_mixed_receipts_and_rejects_extra_chunks(isolated_life):
    driver, life = isolated_life
    store = Neo4jExperienceStore(driver)
    store.claim(life, "owner")
    meta = JournalMetadata(
        "chat",
        "request",
        "observation",
        "hermes",
        "user",
        datetime.now(timezone.utc).isoformat(),
        None,
        (),
    )
    receipts = [
        b"first",
        b"x" * (experience_store._CHUNK_BYTES + 3),
        b"legacy",
        b"",
        b"last",
    ]
    try:
        for i, receipt in enumerate(receipts):
            record = store.append(
                life, "owner", str(i), b"payload", None if i == 2 else meta
            )
            store.complete(life, "owner", record.sequence, receipt)
        page = store.inspect_conversation_messages(life, "chat")
        assert [r.receipt for r in page.records] == receipts
        assert [r.payload for r in page.records] == [None, None, b"payload", None, None]
        with driver.session(database="neo4j") as session:
            session.run(
                "CREATE (:SophiaMemoryChunk {life_id:$life,record_key:'journal:5',"
                "kind:'receipt',position:1,data:$data})",
                life=life,
                data=bytearray(b"extra"),
            ).consume()
        with pytest.raises(CorruptExperienceStore):
            store.inspect_conversation_messages(life, "chat")
    finally:
        store.release(life, "owner")


def test_journal_checkpoint_suffix_and_retry(isolated_life):
    driver, life = isolated_life
    store = Neo4jExperienceStore(driver)
    store.claim(life, "first")
    assert store.load(life, "first") == StoreState(None, ())
    payload = bytes(range(256)) * 2300
    receipt = b"receipt" * 41000
    entry = JournalEntry(1, "event-a", payload, None)
    assert store.append(life, "first", "event-a", payload) == entry
    assert store.append(life, "first", "event-a", payload) == entry
    with pytest.raises(JournalConflictError, match="conflicting payload"):
        store.append(life, "first", "event-a", b"different")
    with pytest.raises(JournalConflictError, match="pending"):
        store.append(life, "first", "event-b", payload)
    with pytest.raises(JournalConflictError):
        store.complete(life, "first", 2, receipt)
    with pytest.raises(JournalConflictError, match="latest completed"):
        store.checkpoint(life, "first", Checkpoint(1, b"snapshot"))
    store.complete(life, "first", 1, receipt)
    store.complete(life, "first", 1, receipt)
    with pytest.raises(JournalConflictError, match="conflicting receipt"):
        store.complete(life, "first", 1, b"different")
    checkpoint = Checkpoint(1, payload[::-1])
    store.checkpoint(life, "first", checkpoint)
    store.checkpoint(life, "first", checkpoint)
    pending = store.append(life, "first", "event-b", payload)
    assert pending.sequence == 2 and pending.receipt is None
    store.release(life, "first")
    reopened = Neo4jExperienceStore(driver)
    reopened.claim(life, "second")
    assert reopened.load(life, "second") == StoreState(
        checkpoint, (pending,), ((1, "event-a", receipt),)
    )
    assert reopened.append(life, "second", "event-a", payload) == JournalEntry(
        1, "event-a", payload, receipt
    )
    reopened.complete(life, "second", 2, b"")
    assert reopened.load(life, "second").entries[0].receipt == b""
    with driver.session(database="neo4j") as session:
        chunks = list(
            session.run(
                "MATCH (n:SophiaMemoryChunk {life_id:$life}) RETURN n.data AS data",
                life=life,
            )
        )
        assert len(chunks) >= 10
        assert all(
            0 < len(chunk["data"]) <= experience_store._CHUNK_BYTES for chunk in chunks
        )
        assert (
            session.run(
                "MATCH (n:Node {life_id:$life}) RETURN count(n) AS count", life=life
            ).single(strict=True)["count"]
            == 0
        )


def test_browse_snapshots_count_indexed_metadata_and_preserve_legacy_gaps(
    isolated_life,
):
    from sophia.cognition.inspection import CognitiveInspector

    driver, life = isolated_life
    store = Neo4jExperienceStore(driver)
    store.claim(life, "test")
    base = datetime(2026, 12, 23, tzinfo=timezone.utc)
    inspector = CognitiveInspector(store, None)

    def append(
        identity,
        conversation,
        request,
        *,
        role="user",
        kind="observation",
        source="hermes",
        content=None,
        occurred_at=base,
        complete=True,
    ):
        event = Experience(
            life_id=life,
            event_id=identity,
            conversation_id=conversation,
            request_id=request,
            kind=kind,
            source=source,
            role=role,
            occurred_at=occurred_at,
            content_json=canonical_json(content),
        )
        # The browsing path must not decode these deliberately opaque journal bytes.
        entry = store.append(life, "test", identity, b"opaque", journal_metadata(event))
        if complete:
            store.complete(life, "test", entry.sequence, b"opaque receipt")
        return entry.sequence

    try:
        empty = inspector.browse("life", life, None, None, None, 50)
        assert empty.availability == "available"
        (empty_item,) = empty.items
        assert empty_item.summary.occurrence_count == 0
        assert empty_item.summary.first_sequence is None
        assert empty_item.summary.role_counts == {}
        legacy = store.append(life, "test", "legacy", b"legacy")
        store.complete(life, "test", legacy.sequence, b"legacy receipt")
        append("user", "z-first", "z-request")
        append(
            "annotation",
            "z-first",
            "z-request",
            source="sophia",
            role="graph_annotation",
            kind="processing_result",
            content={
                "status": "completed",
                "result": {
                    "stored_node_ids": ["id", "id"],
                    "stored_edge_ids": ["edge"],
                },
            },
            occurred_at=(base + timedelta(seconds=1)).astimezone(
                timezone(timedelta(hours=5))
            ),
        )
        append(
            "association",
            "z-first",
            "a-request",
            source="sophia",
            role="association_query",
            kind="recollection",
            content={"status": "accepted"},
            occurred_at=base + timedelta(seconds=2),
        )
        append(
            "old-status",
            "z-first",
            "a-request",
            source="sophia",
            role="association_query",
            kind="processing_result",
            content={},
        )
        pending = append("pending", "a-second", "z-request", complete=False)
        whole = inspector.browse("life", life, None, None, None, 50)
        (item,) = whole.items
        total = item.summary
        assert whole.availability == "partial"
        assert (total.occurrence_count, total.completed_count, total.indexed_count) == (
            6,
            5,
            5,
        )
        assert (total.first_sequence, total.last_sequence) == (1, 6)
        assert total.first_occurred_at == base
        assert total.last_occurred_at == base + timedelta(seconds=2)
        assert (total.conversation_count, total.request_count) == (2, 3)
        assert total.association_query_count == 2
        assert total.association_status_counts == {"accepted": 1}
        assert total.graph_annotation_count == total.graph_result_count == 1
        assert (total.graph_stored_node_count, total.graph_stored_edge_count) == (2, 1)

        first = inspector.browse("conversation", life, None, None, None, 1)
        assert first.availability == "partial"
        assert first.high_watermark == 6 and first.next_cursor
        assert first.items[0].id == "z-first"  # admission order, not alphabetical
        assert first.items[0].summary.occurrence_count == 4
        turns = inspector.browse("request", life, "z-first", None, None, 10)
        assert [turn.id for turn in turns.items] == ["z-request", "a-request"]
        assert turns.items[1].summary.association_status_counts == {"accepted": 1}
        exact = inspector.browse("request", life, "z-first", "a-request", None, 10)
        assert [turn.id for turn in exact.items] == ["a-request"]

        store.complete(life, "test", pending, b"later receipt")
        append("newer", "a-second", "newer-request")
        second = inspector.browse(
            "conversation", life, None, None, first.next_cursor, 1
        )
        assert second.high_watermark == 6 and second.next_cursor is None
        assert second.items[0].id == "a-second"
        assert second.items[0].summary.occurrence_count == 1
        assert second.items[0].summary.completed_count == 0
        fresh = inspector.browse("conversation", life, "a-second", None, None, 10)
        assert fresh.items[0].summary.occurrence_count == 2
        assert fresh.items[0].summary.completed_count == 2
        with pytest.raises(ValueError, match="scope"):
            inspector.browse("request", life, "z-first", None, first.next_cursor, 1)

        filtered = store.inspect_page(
            life,
            roles=("association_query",),
            include_payload=True,
            limit=10,
        )
        assert filtered is not None
        assert [row.event_id for row in filtered.records] == [
            "legacy",
            "association",
            "old-status",
        ]
        assert all(row.payload is not None for row in filtered.records)
    finally:
        store.release(life, "test")


def test_browse_legacy_scope_gaps_only_affect_possible_matching_scopes(isolated_life):
    from sophia.cognition.experience_store import JournalMetadata
    from sophia.cognition.inspection import CognitiveInspector

    driver, life = isolated_life
    store = Neo4jExperienceStore(driver)
    store.claim(life, "test")
    inspector = CognitiveInspector(store, None)

    def append(event_id, conversation_id, request_id):
        entry = store.append(
            life,
            "test",
            event_id,
            b"opaque",
            JournalMetadata(
                conversation_id=conversation_id,
                request_id=request_id,
                experience_kind="observation",
                source="test",
                role="user",
                occurred_at="2026-12-23T00:00:00+00:00",
                produced_at=None,
                related_event_ids=(),
            ),
        )
        store.complete(life, "test", entry.sequence, b"receipt")

    try:
        append("wanted", "selected", "target")
        append("other-conversation", "elsewhere", "unindexed")
        # Retain an indexed conversation but remove its historical request
        # key. This cannot affect the selected conversation's coverage.
        with driver.session(database="neo4j") as session:
            session.run(
                "MATCH (j:SophiaExperienceJournal {life_id:$life,event_id:'other-conversation'}) "
                "REMOVE j.request_id",
                life=life,
            ).consume()
        selected = inspector.browse("conversation", life, "selected", None, None, 50)
        assert selected.availability == "available"
        assert selected.items[0].summary.occurrence_count == 1
        other = inspector.browse("conversation", life, "elsewhere", None, None, 50)
        assert other.availability == "partial"
        assert (
            inspector.browse("conversation", life, None, None, None, 50).availability
            == "partial"
        )

        append("other-request", "unknown-conversation", "different-request")
        with driver.session(database="neo4j") as session:
            session.run(
                "MATCH (j:SophiaExperienceJournal {life_id:$life,event_id:'other-request'}) "
                "REMOVE j.conversation_id",
                life=life,
            ).consume()
        # The missing conversation can affect conversation coverage. Its
        # known, different request cannot affect this exact request.
        exact = inspector.browse("request", life, "selected", "target", None, 50)
        assert exact.availability == "available"
        assert exact.items[0].summary.occurrence_count == 1
        assert (
            inspector.browse("request", life, "selected", None, None, 50).availability
            == "partial"
        )
        assert (
            inspector.browse(
                "conversation", life, "selected", None, None, 50
            ).availability
            == "partial"
        )

        legacy = store.append(life, "test", "unknown-scope", b"legacy")
        store.complete(life, "test", legacy.sequence, b"receipt")
        # Unknown conversation and request could belong to any exact scope.
        assert (
            inspector.browse(
                "request", life, "selected", "target", None, 50
            ).availability
            == "partial"
        )
    finally:
        store.release(life, "test")


def test_browse_caps_categories_without_losing_total_counts(isolated_life):
    from sophia.cognition.experience_store import JournalMetadata
    from sophia.cognition.inspection import CognitiveInspector

    driver, life = isolated_life
    store = Neo4jExperienceStore(driver)
    store.claim(life, "test")
    try:
        for index in range(34):
            entry = store.append(
                life,
                "test",
                f"event-{index}",
                b"opaque",
                JournalMetadata(
                    conversation_id="conversation",
                    request_id="request",
                    experience_kind="observation",
                    source="test",
                    role=f"role-{index:02d}",
                    occurred_at="2026-12-23T00:00:00+00:00",
                    produced_at=None,
                    related_event_ids=(),
                ),
            )
            store.complete(life, "test", entry.sequence, b"receipt")
        page = CognitiveInspector(store, None).browse("life", life, None, None, None, 1)
        summary = page.items[0].summary
        assert summary.occurrence_count == 34
        assert summary.completed_count == 34
        assert summary.indexed_count == 34
        assert summary.counts_truncated
        assert sum(summary.role_counts.values()) == 32
        assert summary.experience_kind_counts == {"observation": 34}
        assert page.availability == "partial"
        assert page.reason is not None and "outside" in page.reason
    finally:
        store.release(life, "test")


def test_inspection_pagination_and_verified_readback_preserve_live_life(isolated_life):
    from functools import partial

    from sophia.cognition.experience_service import ExperienceCoordinator
    from sophia.cognition.inspection import CognitiveInspector
    from sophia.ingestion.proposal_processing_store import Neo4jProposalProcessingStore

    driver, life = isolated_life

    class LegacyStore(Neo4jExperienceStore):
        def append(self, life_id, writer_id, event_id, payload, metadata=None):
            return super().append(life_id, writer_id, event_id, payload)

    def event(identity, conversation, role="assistant", content=None):
        return Experience(
            life_id=life,
            event_id=identity,
            conversation_id=conversation,
            request_id="request-" + identity,
            kind=ExperienceKind.PROCESSING_RESULT,
            source="sophia",
            role=role,
            occurred_at=datetime(2026, 12, 23, tzinfo=timezone.utc),
            content_json=canonical_json(
                content if content is not None else {"text": identity}
            ),
        )

    previous = ContinuingMemory(LegacyStore(driver), life)
    previous.admit(ExperienceEncoder().encode(event("legacy", "other")))
    previous.close()

    store = Neo4jExperienceStore(driver)
    memory = ContinuingMemory(store, life)
    coordinator = ExperienceCoordinator(
        memory, ExperienceEncoder(), ExperienceDecoder()
    )
    graph_store = Neo4jProposalProcessingStore(
        driver, life, owned_transaction=coordinator.run_owned_transaction
    )
    inspector = CognitiveInspector(
        store,
        coordinator,
        graph_steps=partial(
            Neo4jProposalProcessingStore.inspect_steps, driver, "neo4j"
        ),
        graph_step=partial(Neo4jProposalProcessingStore.inspect_step, driver, "neo4j"),
    )
    try:
        graph_store.begin("graph-proposal", {"proposal_id": "graph-proposal"})
        graph_store.remember(
            "graph-proposal",
            "recognition",
            {"memory": {"status": "matched", "observations": ["legacy"]}},
        )
        graph_store.remember(
            "graph-proposal", "node:0:park", {"edge_uuid": "recorded-placement-edge"}
        )
        graph_store.remember(
            "graph-proposal",
            "node:0",
            {"inspection": {"supporting_event_ids": ["legacy"]}},
        )
        graph = event(
            "graph",
            "conversation",
            "graph_annotation",
            {
                "status": "completed",
                "proposal_id": "graph-proposal",
                "result": {
                    "stored_node_ids": ["actual-node"],
                    "stored_edge_ids": [],
                    "resolved_mentions": [],
                },
            },
        )
        coordinator.admit(graph)
        coordinator.admit(event("third", "conversation"))
        filtered = inspector.timeline(life, "conversation", None, None, None, 1)
        assert not filtered.records and filtered.next_cursor
        assert filtered.high_watermark == 3
        coordinator.admit(event("fourth", "conversation"))
        page = inspector.timeline(
            life, "conversation", None, filtered.next_cursor, None, 1
        )
        assert [record.record_id for record in page.records] == ["graph"]
        assert page.high_watermark == 3 and page.next_cursor
        with pytest.raises(ValueError, match="scope"):
            inspector.timeline(life, "other", None, page.next_cursor, None, 1)
        last = inspector.timeline(life, "conversation", None, page.next_cursor, None, 1)
        assert [record.record_id for record in last.records] == ["third"]
        assert last.next_cursor is None
        following = inspector.timeline(life, "conversation", None, None, 3, 2)
        assert [record.record_id for record in following.records] == ["fourth"]

        detail = inspector.event(life, "graph")
        assert detail is not None and detail.detail.kind == "graph"
        assert detail.detail.node_ids == ("actual-node",)
        steps = {
            step.detail.operation: step
            for ref in detail.references
            if ref.kind == "graph_step"
            if (step := inspector.event(life, ref.id)) is not None
        }
        assert steps["recognition"].outcome == "matched"
        assert [(ref.relation, ref.id) for ref in steps["recognition"].references] == [
            ("graph_annotation", "graph"),
            ("recalled_observation", "legacy"),
        ]
        (support,) = [
            ref
            for ref in steps["node:0"].references
            if ref.relation == "recognition_support"
        ]
        assert support.kind == "experience" and support.id == "legacy"
        placement_detail = steps["node:0:park"]
        assert placement_detail is not None and placement_detail.detail.kind == "graph"
        assert placement_detail.detail.edge_ids == ("recorded-placement-edge",)
        readback = inspector.readback(life, "graph")
        assert readback is not None and readback.source == "verified_retained"
        assert readback.content == graph.content
        assert inspector.event(life, "legacy") is not None
        scopes = inspector.scopes("conversation", life, None, None, 10)
        assert scopes.availability == "partial"
        assert [scope.id for scope in scopes.scopes] == ["conversation"]
        browse = inspector.browse("conversation", life, "conversation", None, None, 10)
        assert browse.items[0].summary.graph_annotation_count == 1
        assert browse.items[0].summary.graph_result_count == 1
        assert browse.items[0].summary.graph_stored_node_count == 1
        with driver.session(database="neo4j") as session:
            session.run(
                "MATCH (j:SophiaExperienceJournal {life_id:$life,event_id:'graph'}) "
                "SET j.graph_stored_node_count=2",
                life=life,
            ).consume()
            with pytest.raises(CorruptExperienceStore, match="summary index"):
                inspector.event(life, "graph")
            session.run(
                "MATCH (j:SophiaExperienceJournal {life_id:$life,event_id:'graph'}) "
                "SET j.graph_stored_node_count=1",
                life=life,
            ).consume()
        assert memory.sequence == 4
        prefixed_ids = (
            "delivery-stage:import-1",
            "operation-stage:import-2",
            "graph-step:import-3",
        )
        for identity in prefixed_ids:
            coordinator.admit(event(identity, "conversation"))
        prefixed = inspector.timeline(life, "conversation", None, None, 4, 10)
        assert tuple(record.record_id for record in prefixed.records) == prefixed_ids
        for identity in prefixed_ids:
            record = inspector.event(life, identity)
            assert record is not None and record.record_id == identity
            assert record.detail.kind == "receipt"
            material = inspector.readback(life, identity)
            assert material is not None and material.content == {"text": identity}
    finally:
        memory.close()


@pytest.mark.parametrize(
    ("damage", "failure"),
    [
        ({"lease_until": 1}, OwnershipError),
        ({"lease_until": "invalid"}, OwnershipError),
        ({"completed_sequence": 1}, CorruptExperienceStore),
    ],
)
def test_failed_renewal_preserves_previous_lease_and_lock(
    isolated_life, damage, failure
):
    driver, life = isolated_life
    store = Neo4jExperienceStore(driver)
    store.claim(life, "writer")
    with driver.session(database="neo4j") as session:
        query = "MATCH (l:SophiaMemoryLife {life_id:$life}) "
        before = session.run(
            query + "SET l += $damage RETURN properties(l) AS state",
            life=life,
            damage=damage,
        ).single(strict=True)["state"]
        with pytest.raises(failure):
            store.renew(life, "writer")
        after = session.run(query + "RETURN properties(l) AS state", life=life).single(
            strict=True
        )["state"]
        assert after == before


def test_one_writer_and_database_clock_fencing(isolated_life):
    driver, life = isolated_life
    store = Neo4jExperienceStore(driver, lease_seconds=10)
    store.claim(life, "bootstrap")
    store.release(life, "bootstrap")
    barrier = Barrier(2)

    def claim(writer: str) -> str | None:
        barrier.wait()
        try:
            store.claim(life, writer)
        except OwnershipError:
            return None
        return writer

    with ThreadPoolExecutor(max_workers=2) as executor:
        winners = [
            writer
            for writer in executor.map(claim, ("one", "two"))
            if writer is not None
        ]
    assert len(winners) == 1
    store.release(life, winners[0])
    short_lease = Neo4jExperienceStore(driver, lease_seconds=1)
    short_lease.claim(life, "old")
    short_lease.renew(life, "old")
    with pytest.raises(OwnershipError):
        store.claim(life, "new")
    deadline = monotonic() + 5
    while True:
        try:
            store.claim(life, "new")
            break
        except OwnershipError:
            assert monotonic() < deadline, "database-clock lease did not expire"
            sleep(0.1)
    for operation in (
        lambda: short_lease.append(life, "old", "late", b"data"),
        lambda: short_lease.run_owned(
            life, "old", lambda tx: pytest.fail("stale transaction ran")
        ),
        lambda: short_lease.load(life, "old"),
        lambda: short_lease.renew(life, "old"),
        lambda: short_lease.complete(life, "old", 1, b"receipt"),
        lambda: short_lease.checkpoint(life, "old", Checkpoint(0, b"stale")),
    ):
        with pytest.raises(OwnershipError):
            operation()
    short_lease.release(life, "old")
    assert store.append(life, "new", "fresh", b"data").sequence == 1
    with driver.session(database="neo4j") as session:
        state = session.run(
            "MATCH (l:SophiaMemoryLife {life_id:$life}) RETURN l.fence AS fence, l.writer_id AS owner",
            life=life,
        ).single(strict=True)
        assert state["fence"] == 4 and state["owner"] == "new"


def test_expired_generation_cannot_write_after_same_writer_token_reclaimed(
    isolated_life,
):
    driver, life = isolated_life
    old = Neo4jExperienceStore(driver, lease_seconds=1)
    old.claim(life, "same-token")
    deadline = monotonic() + 5
    while True:
        with driver.session(database="neo4j") as session:
            expired = session.run(
                "MATCH (l:SophiaMemoryLife {life_id:$life}) "
                "RETURN l.lease_until <= datetime.realtime().epochMillis AS expired",
                life=life,
            ).single(strict=True)["expired"]
        if expired:
            break
        assert monotonic() < deadline
        sleep(0.1)
    successor = Neo4jExperienceStore(driver)
    successor.claim(life, "same-token")
    with pytest.raises(OwnershipError):
        old.renew(life, "same-token")
    with pytest.raises(OwnershipError):
        old.append(life, "same-token", "stale-event", b"data")
    old.release(life, "same-token")
    assert successor.append(life, "same-token", "current-event", b"data").sequence == 1


def test_locked_admission_crosses_expiry_and_renews_before_takeover(
    isolated_life, monkeypatch
):
    driver, life = isolated_life
    store = Neo4jExperienceStore(driver, lease_seconds=1)
    store.claim(life, "writer")
    entered, finish = Event(), Event()
    actual = experience_store.write_chunks

    def hold(*args, **kwargs):
        actual(*args, **kwargs)
        entered.set()
        assert finish.wait(5)

    monkeypatch.setattr(experience_store, "write_chunks", hold)
    with ThreadPoolExecutor(max_workers=2) as executor:
        admission = executor.submit(
            store.append, life, "writer", "observation", b"data"
        )
        try:
            assert entered.wait(5)
            sleep(1.15)
            contender = executor.submit(store.claim, life, "contender")
            sleep(0.15)
            assert (
                not contender.done()
            ), "lease takeover must await the life transaction lock"
        finally:
            finish.set()
        assert admission.result(timeout=5).sequence == 1
        with pytest.raises(OwnershipError):
            contender.result(timeout=5)


def test_checkpoint_fallback_preserves_corrupt_generation_and_journal(isolated_life):
    driver, life = isolated_life
    store = Neo4jExperienceStore(driver)
    store.claim(life, "writer")
    first, second = Checkpoint(1, b"first snapshot"), Checkpoint(2, b"second snapshot")
    for sequence, checkpoint in enumerate((first, second), 1):
        store.append(life, "writer", str(sequence), bytes([sequence]))
        store.complete(life, "writer", sequence, bytes([sequence * 2]))
        store.checkpoint(life, "writer", checkpoint)
    with driver.session(database="neo4j") as session:
        state = session.run(
            "MATCH (l:SophiaMemoryLife {life_id:$life}) RETURN l.checkpoint_generation AS active, "
            "l.previous_checkpoint_generation AS previous",
            life=life,
        ).single(strict=True)
        active, previous = state["active"], state["previous"]
        session.run(
            "MATCH (c:SophiaMemoryChunk {life_id:$life,record_key:$key,kind:'payload',position:0}) "
            "SET c.data=$data",
            life=life,
            key="checkpoint:" + active,
            data=bytearray(b"x" * len(second.payload)),
        ).consume()
    assert store.load(life, "writer") == StoreState(
        first, (JournalEntry(2, "2", b"\x02", b"\x04"),), ((1, "1", b"\x02"),), True
    )
    with driver.session(database="neo4j") as session:
        assert (
            session.run(
                "MATCH (l:SophiaMemoryLife {life_id:$life}) RETURN l.checkpoint_generation AS active",
                life=life,
            ).single(strict=True)["active"]
            == active
        )
        session.run(
            "MATCH (c:SophiaMemoryChunk {life_id:$life,record_key:$key,kind:'payload',position:0}) "
            "DELETE c",
            life=life,
            key="checkpoint:" + previous,
        ).consume()
    with pytest.raises(CorruptExperienceStore):
        store.load(life, "writer")
    genesis = store.load(life, "writer", previous=True)
    assert genesis == StoreState(
        None,
        (
            JournalEntry(1, "1", b"\x01", b"\x02"),
            JournalEntry(2, "2", b"\x02", b"\x04"),
        ),
        recovered=True,
    )
    with driver.session(database="neo4j") as session:
        session.run(
            "MATCH (c:SophiaMemoryChunk {life_id:$life,record_key:'journal:1',kind:'payload'}) DELETE c",
            life=life,
        ).consume()
    with pytest.raises(CorruptExperienceStore):
        store.load(life, "writer", genesis=True)


def test_owner_directed_recovery_does_not_republish_rejected_active_as_fallback(
    isolated_life,
):
    driver, life = isolated_life
    store = Neo4jExperienceStore(driver)
    store.claim(life, "writer")
    first, rejected = Checkpoint(1, b"first"), Checkpoint(2, b"rejected by decoder")
    for sequence, checkpoint in enumerate((first, rejected), 1):
        store.append(life, "writer", str(sequence), bytes([sequence]))
        store.complete(life, "writer", sequence, bytes([sequence * 2]))
        store.checkpoint(life, "writer", checkpoint)
    assert store.load(life, "writer").checkpoint == rejected
    recovery = store.load(life, "writer", previous=True)
    assert recovery.recovered and recovery.checkpoint == first
    assert recovery.entries == (JournalEntry(2, "2", b"\x02", b"\x04"),)
    restored = Checkpoint(2, b"repaired by decoder")
    store.checkpoint(life, "writer", restored)
    with driver.session(database="neo4j") as session:
        state = session.run(
            "MATCH (l:SophiaMemoryLife {life_id:$life}) "
            "RETURN l.checkpoint_generation AS active,l.previous_checkpoint_generation AS previous",
            life=life,
        ).single(strict=True)
        assert state["previous"].startswith(
            "1:" + hashlib.sha256(first.payload).hexdigest()
        )
        rejected_generation = session.run(
            "MATCH (c:SophiaMemoryCheckpoint {life_id:$life,sequence:2}) "
            "WHERE c.quarantined=true RETURN c.generation AS generation, c.quarantine_reason AS reason",
            life=life,
        ).single(strict=True)
        assert rejected_generation["reason"] == "owner_rejected"
        assert rejected_generation["generation"] not in (
            state["active"],
            state["previous"],
        )
        session.run(
            "MATCH (c:SophiaMemoryChunk {life_id:$life,record_key:$key,kind:'payload'}) DELETE c",
            life=life,
            key="checkpoint:" + state["active"],
        ).consume()
    assert store.load(life, "writer").checkpoint == first


def test_checkpoint_retention_prunes_only_verified_healthy_copies(isolated_life):
    driver, life = isolated_life
    store = Neo4jExperienceStore(driver)
    store.claim(life, "writer")
    for sequence in range(1, 6):
        event_id = str(sequence)
        payload, receipt = bytes([sequence]), bytes([sequence + 10])
        store.append(life, "writer", event_id, payload)
        store.complete(life, "writer", sequence, receipt)
        snapshot = Checkpoint(
            sequence, bytes([sequence]) * (experience_store._CHUNK_BYTES + 3)
        )
        store.checkpoint(life, "writer", snapshot)
        store.checkpoint(life, "writer", snapshot)  # identical retry
        with driver.session(database="neo4j") as session:
            if sequence == 1:
                # Existing data from the original deterministic generation format
                # must remain readable, and can later be safely pruned.
                generation = session.run(
                    "MATCH (l:SophiaMemoryLife {life_id:$life}) RETURN l.checkpoint_generation AS generation",
                    life=life,
                ).single(strict=True)["generation"]
                legacy = "1:" + hashlib.sha256(snapshot.payload).hexdigest()
                session.run(
                    "MATCH (c:SophiaMemoryChunk {life_id:$life,record_key:$old}) SET c.record_key=$new",
                    life=life,
                    old="checkpoint:" + generation,
                    new="checkpoint:" + legacy,
                ).consume()
                session.run(
                    "MATCH (c:SophiaMemoryCheckpoint {life_id:$life,generation:$old}) SET c.generation=$legacy "
                    "WITH c MATCH (l:SophiaMemoryLife {life_id:$life}) SET l.checkpoint_generation=$legacy",
                    life=life,
                    old=generation,
                    legacy=legacy,
                ).consume()
            generations = list(
                session.run(
                    "MATCH (c:SophiaMemoryCheckpoint {life_id:$life}) RETURN c.generation AS generation, "
                    "c.sequence AS sequence, coalesce(c.quarantined,false) AS quarantined",
                    life=life,
                )
            )
            healthy = [row for row in generations if not row["quarantined"]]
            assert {row["sequence"] for row in healthy} == set(
                range(max(1, sequence - 1), sequence + 1)
            )
            assert len(healthy) == min(2, sequence)
            assert {row["sequence"] for row in generations if row["quarantined"]} == (
                {2} if sequence >= 4 else set()
            )
            checkpoint_chunks = list(
                session.run(
                    "MATCH (c:SophiaMemoryChunk {life_id:$life}) WHERE c.record_key STARTS WITH 'checkpoint:' "
                    "RETURN c.record_key AS key, c.position AS position",
                    life=life,
                )
            )
            assert {row["key"] for row in checkpoint_chunks} == {
                "checkpoint:" + row["generation"] for row in generations
            }
            assert len(checkpoint_chunks) == 2 * len(generations) - int(sequence >= 4)
            journal_chunks = list(
                session.run(
                    "MATCH (c:SophiaMemoryChunk {life_id:$life}) WHERE c.record_key STARTS WITH 'journal:' "
                    "RETURN c.record_key AS key, c.kind AS kind",
                    life=life,
                )
            )
            assert {(row["key"], row["kind"]) for row in journal_chunks} == {
                (f"journal:{i}", kind)
                for i in range(1, sequence + 1)
                for kind in ("payload", "receipt")
            }
            if sequence == 3:
                # Damage the previous generation (sequence 2). The next healthy
                # publication must quarantine and retain its surviving chunk.
                previous = next(
                    row["generation"] for row in generations if row["sequence"] == 2
                )
                session.run(
                    "MATCH (c:SophiaMemoryChunk {life_id:$life,record_key:$key,kind:'payload',position:0}) DELETE c",
                    life=life,
                    key="checkpoint:" + previous,
                ).consume()
        assert store.load(life, "writer").checkpoint == snapshot
    assert store.append(life, "writer", "1", b"\x01") == JournalEntry(
        1, "1", b"\x01", b"\x0b"
    )


def test_interruptions_roll_back_before_admission_receipt_or_publication(
    isolated_life, monkeypatch
):
    driver, life = isolated_life
    store = Neo4jExperienceStore(driver)
    store.claim(life, "writer")
    actual = experience_store.write_chunks

    def interrupted(*args, **kwargs):
        actual(*args, **kwargs)
        raise RuntimeError("after chunks, before publication")

    with monkeypatch.context() as patch:
        patch.setattr(experience_store, "write_chunks", interrupted)
        with pytest.raises(RuntimeError, match="after chunks"):
            store.append(life, "writer", "first", b"observation")
    assert store.load(life, "writer") == StoreState(None, ())
    entry = store.append(life, "writer", "first", b"observation")
    with monkeypatch.context() as patch:
        patch.setattr(experience_store, "write_chunks", interrupted)
        with pytest.raises(RuntimeError, match="after chunks"):
            store.complete(life, "writer", entry.sequence, b"receipt")
    assert store.load(life, "writer").entries == (entry,)
    store.complete(life, "writer", entry.sequence, b"receipt")
    initial = Checkpoint(1, b"initial snapshot")
    store.checkpoint(life, "writer", initial)
    entry2 = store.append(life, "writer", "next", b"new observation")
    store.complete(life, "writer", entry2.sequence, b"receipt2")
    with monkeypatch.context() as patch:
        patch.setattr(experience_store, "write_chunks", interrupted)
        with pytest.raises(RuntimeError, match="after chunks"):
            store.checkpoint(life, "writer", Checkpoint(2, b"new snapshot"))
    persisted = store.load(life, "writer")
    assert persisted.checkpoint == initial
    assert persisted.entries == (
        JournalEntry(2, "next", b"new observation", b"receipt2"),
    )
    store.checkpoint(life, "writer", Checkpoint(2, b"new snapshot"))


@pytest.mark.parametrize("covered", [False, True])
def test_missing_journal_chunk_never_returns_unverified_payload(isolated_life, covered):
    driver, life = isolated_life
    store = Neo4jExperienceStore(driver)
    store.claim(life, "writer")
    entry = store.append(life, "writer", "first", b"experience")
    store.complete(life, "writer", entry.sequence, b"receipt")
    if covered:
        store.checkpoint(life, "writer", Checkpoint(1, b"checkpoint"))
    with driver.session(database="neo4j") as session:
        session.run(
            "MATCH (c:SophiaMemoryChunk {life_id:$life,record_key:'journal:1',kind:'payload'}) DELETE c",
            life=life,
        ).consume()
    with pytest.raises(CorruptExperienceStore):
        store.load(life, "writer")
    with pytest.raises(CorruptExperienceStore):
        store.load(life, "writer", genesis=True)
    with pytest.raises(CorruptExperienceStore):
        store.append(life, "writer", "first", b"experience")
    if covered:
        with driver.session(database="neo4j") as session:
            session.run(
                "MATCH (c:SophiaMemoryChunk {life_id:$life}) "
                "WHERE c.record_key STARTS WITH 'checkpoint:' DELETE c",
                life=life,
            ).consume()
        with pytest.raises(CorruptExperienceStore):
            store.checkpoint(life, "writer", Checkpoint(1, b"replacement"))


def test_real_cliste_owner_restarts_from_checkpoint_and_journal_suffix(isolated_life):
    driver, life = isolated_life
    store = Neo4jExperienceStore(driver)
    encoder, decoder = ExperienceEncoder(), ExperienceDecoder()
    cue = torch.randn(
        (1, 2048), generator=torch.Generator().manual_seed(231), dtype=torch.complex64
    )

    def event(event_id: str, text: str = "The rain returned.\n") -> Experience:
        return Experience(
            life_id=life,
            event_id=event_id,
            conversation_id="conversation",
            request_id=event_id,
            kind=ExperienceKind.OBSERVATION,
            source="Hermes",
            role="user",
            occurred_at=datetime(2026, 12, 22, tzinfo=timezone.utc),
            content_json=canonical_json({"text": text}),
        )

    first = ContinuingMemory(store, life, checkpoint_interval=2)
    accepted = [event("event-1"), event("event-2"), event("event-3", "Rain stopped.")]
    encoded = [encoder.encode(experience, cue) for experience in accepted]
    receipts = [first.admit(experience) for experience in encoded]
    assert [receipt.sequence for receipt in receipts] == [1, 2, 3]
    assert len({receipt.whole_digest for receipt in receipts}) == 3
    assert first.admit(encoded[0]) == receipts[0]
    with pytest.raises(JournalConflictError):
        first.admit(encoder.encode(event("event-1", "Altered content"), cue))
    persisted = store.load(life, first._writer_id)
    assert persisted.checkpoint is not None and persisted.checkpoint.sequence == 2
    assert persisted.receipts == tuple(
        (receipt.sequence, receipt.event_id, receipt.to_bytes())
        for receipt in receipts[:2]
    )
    assert persisted.entries == (
        JournalEntry(3, "event-3", encoded[2].to_bytes(), receipts[2].to_bytes()),
    )
    # Simulate a stopped service without a final checkpoint. The next owner can
    # only recover through the durable prefix and exact replay of the suffix.
    first._stop_heartbeat()
    store.release(life, first._writer_id)
    recovered = ContinuingMemory(
        Neo4jExperienceStore(driver), life, checkpoint_interval=2
    )
    try:
        assert recovered.sequence == 3
        recalls = {
            decoded.experience.event_id: decoded
            for decoded in map(decoder.decode, recovered.recall(cue))
        }
        for receipt, original in zip(receipts, accepted, strict=True):
            assert recalls[receipt.event_id].receipt == receipt
            assert recalls[receipt.event_id].experience == original
            assert torch.equal(recalls[receipt.event_id].cues, cue)
        assert recovered.admit(encoded[0]) == receipts[0]
    finally:
        recovered.close()

    # A checkpoint can have a valid storage digest and an invalid Cliste format.
    # The owner must verify the model format, recover through prior receipts and
    # publish a repaired generation, preserving the rejected bytes for inspection.
    maintenance = Neo4jExperienceStore(driver)
    maintenance.claim(life, "test-maintenance")
    with driver.session(database="neo4j") as session:
        good_generation = session.run(
            "MATCH (l:SophiaMemoryLife {life_id:$life}) RETURN l.checkpoint_generation AS generation",
            life=life,
        ).single(strict=True)["generation"]
    bad = Checkpoint(3, b"checksum valid, Cliste checkpoint invalid")
    maintenance.checkpoint(life, "test-maintenance", bad)
    maintenance.release(life, "test-maintenance")
    repairing_store = Neo4jExperienceStore(driver)
    repaired = ContinuingMemory(repairing_store, life, checkpoint_interval=2)
    try:
        assert repaired.sequence == 3
        assert repaired.admit(encoded[1]) == receipts[1]
        assert {recalled.receipt for recalled in repaired.recall(cue)} == set(receipts)
        restored = repairing_store.load(life, repaired._writer_id)
        assert restored.checkpoint is not None and restored.checkpoint.sequence == 3
        assert restored.checkpoint != bad and not restored.recovered
        with driver.session(database="neo4j") as session:
            state = session.run(
                "MATCH (l:SophiaMemoryLife {life_id:$life}) "
                "RETURN l.checkpoint_generation AS active,l.previous_checkpoint_generation AS previous",
                life=life,
            ).single(strict=True)
        assert (
            state["previous"] == good_generation and state["active"] != good_generation
        )
    finally:
        repaired.close()


def test_real_cliste_repairs_identical_checkpoint_bytes_without_overwriting_damage(
    isolated_life,
):
    driver, life = isolated_life
    store = Neo4jExperienceStore(driver)
    encoder, decoder = ExperienceEncoder(), ExperienceDecoder()
    experience = Experience(
        life_id=life,
        event_id="original",
        conversation_id="conversation",
        request_id="request",
        kind=ExperienceKind.OBSERVATION,
        source="Hermes",
        role="user",
        occurred_at=datetime(2026, 12, 22, tzinfo=timezone.utc),
        content_json=canonical_json({"text": "The lamp is on."}),
    )
    cue = torch.randn(
        (1, 2048), generator=torch.Generator().manual_seed(234), dtype=torch.complex64
    )
    owner = ContinuingMemory(store, life, checkpoint_interval=1)
    try:
        receipt = owner.admit(encoder.encode(experience, cue))
        original = store.load(life, owner._writer_id).checkpoint
        assert original is not None and original.sequence == 1
    finally:
        owner.close()
    with driver.session(database="neo4j") as session:
        damaged_generation = session.run(
            "MATCH (l:SophiaMemoryLife {life_id:$life}) RETURN l.checkpoint_generation AS generation",
            life=life,
        ).single(strict=True)["generation"]
        session.run(
            "MATCH (c:SophiaMemoryChunk {life_id:$life,record_key:$key,kind:'payload',position:0}) DELETE c",
            life=life,
            key="checkpoint:" + damaged_generation,
        ).consume()
        remaining = session.run(
            "MATCH (c:SophiaMemoryChunk {life_id:$life,record_key:$key}) RETURN count(c) AS count",
            life=life,
            key="checkpoint:" + damaged_generation,
        ).single(strict=True)["count"]
    # Canonical Cliste serialization is byte-identical after deterministic
    # replay. A content-derived generation alone would collide with the old
    # damaged physical snapshot and prevent a valid recovery.
    restored_store = Neo4jExperienceStore(driver)
    restored = ContinuingMemory(restored_store, life, checkpoint_interval=1)
    try:
        [result] = restored.recall(cue)
        assert (
            decoder.decode(result).experience == experience
            and result.receipt == receipt
        )
        assert restored_store.load(life, restored._writer_id).checkpoint == original
        with driver.session(database="neo4j") as session:
            state = session.run(
                "MATCH (l:SophiaMemoryLife {life_id:$life}) "
                "MATCH (c:SophiaMemoryCheckpoint {life_id:$life,generation:$damaged}) "
                "RETURN l.checkpoint_generation AS active, c.quarantined AS quarantined",
                life=life,
                damaged=damaged_generation,
            ).single(strict=True)
            assert (
                state["active"] != damaged_generation and state["quarantined"] is True
            )
            assert (
                session.run(
                    "MATCH (c:SophiaMemoryChunk {life_id:$life,record_key:$key}) RETURN count(c) AS count",
                    life=life,
                    key="checkpoint:" + damaged_generation,
                ).single(strict=True)["count"]
                == remaining
            )
            live_generation = state["active"]
            session.run(
                "MATCH (c:SophiaMemoryChunk {life_id:$life,record_key:$key,kind:'payload',position:0}) DELETE c",
                life=life,
                key="checkpoint:" + live_generation,
            ).consume()
        # The verified live owner can publish a newer checkpoint after another
        # storage fault, without restarting merely to select genesis recovery.
        second = experience.model_copy(
            update={"event_id": "second", "request_id": "second"}
        )
        second_receipt = restored.admit(encoder.encode(second, cue))
        assert second_receipt.sequence == 2
        assert {result.receipt for result in restored.recall(cue)} == {
            receipt,
            second_receipt,
        }
        assert restored_store.load(life, restored._writer_id).checkpoint.sequence == 2
        with driver.session(database="neo4j") as session:
            generations = list(
                session.run(
                    "MATCH (c:SophiaMemoryCheckpoint {life_id:$life}) "
                    "RETURN c.generation AS generation, coalesce(c.quarantined,false) AS quarantined",
                    life=life,
                )
            )
            assert {row["generation"] for row in generations if row["quarantined"]} == {
                damaged_generation,
                live_generation,
            }
            assert len([row for row in generations if not row["quarantined"]]) == 1
    finally:
        restored.close()


def test_real_owner_renews_short_lease_while_restore_validation_is_blocked(
    isolated_life, monkeypatch
):
    driver, life = isolated_life
    store = Neo4jExperienceStore(driver)
    experience = Experience(
        life_id=life,
        event_id="restore-observation",
        conversation_id="conversation",
        request_id="request",
        kind=ExperienceKind.OBSERVATION,
        source="Hermes",
        role="user",
        occurred_at=datetime(2026, 12, 22, tzinfo=timezone.utc),
        content_json=canonical_json({"text": "Persist through restore."}),
    )
    cue = torch.randn(
        (1, 2048), generator=torch.Generator().manual_seed(47), dtype=torch.complex64
    )
    initial = ContinuingMemory(store, life, checkpoint_interval=1)
    try:
        receipt = initial.admit(ExperienceEncoder().encode(experience, cue))
    finally:
        initial.close()

    entered, finish = Event(), Event()
    original = ContinuingMemory._verified_base

    def hold(self, state):
        entered.set()
        assert finish.wait(8)
        return original(self, state)

    monkeypatch.setattr(ContinuingMemory, "_verified_base", hold)
    short = Neo4jExperienceStore(driver, lease_seconds=1)
    with ThreadPoolExecutor(max_workers=1) as executor:
        opening = executor.submit(ContinuingMemory, short, life)
        try:
            assert entered.wait(5)
            sleep(1.3)
            assert not opening.done()
            with pytest.raises(OwnershipError):
                store.claim(life, "contender")
        finally:
            finish.set()
        revived = opening.result(timeout=8)
    try:
        [result] = revived.recall(cue)
        assert result.receipt == receipt
        assert ExperienceDecoder().decode(result).experience == experience
    finally:
        revived.close()


@pytest.mark.parametrize("with_body", [False, True])
async def test_fastapi_lifespan_restores_before_consumers_and_checkpoints_before_hcg_close(
    isolated_life, monkeypatch, tmp_path, with_body, request
):
    driver, life = isolated_life
    body_life = "body:" + life

    def remove_empty_body():
        with driver.session(database="neo4j") as session:
            session.run(
                "MATCH (l:SophiaMemoryLife {life_id:$name}) DELETE l",
                name=body_life,
            ).consume()

    if with_body:
        request.addfinalizer(remove_empty_body)
    monkeypatch.setenv("SOPHIA_BODY_IDS", canonical_json([life] if with_body else []))
    api = importlib.import_module("sophia.api.app")
    milvus = importlib.import_module("logos_hcg.sync")
    queue_module = importlib.import_module("sophia.feedback.proposal_queue")
    worker_module = importlib.import_module("sophia.feedback.proposal_worker")
    redis = importlib.import_module("redis")
    # Isolate this lifespan from other tests using the module's existing globals.
    for name in (
        "_planner",
        "_executor",
        "_hcg_client",
        "_cwm_g",
        "_cwm_a",
        "_cwm_a_state",
        "_kg",
        "_jepa_runner",
        "_media_storage",
        "_media_ingestion",
        "_cwm_persistence",
        "_feedback_dispatcher",
        "_feedback_worker",
        "_feedback_worker_task",
        "_proposal_worker",
        "_proposal_worker_task",
        "_maintenance_scheduler",
        "_maintenance_task",
        "_maint_redis",
        "_maint_event_bus",
        "_event_bus",
        "_redis_direct",
    ):
        monkeypatch.setattr(api, name, None)
    for name, value in {
        "SOPHIA_MEMORY_LIFE_ID": life,
        "SOPHIA_MEMORY_CHECKPOINT_INTERVAL": "64",
        "SOPHIA_FEEDBACK_ENABLED": "true",
        "SOPHIA_MAINTENANCE_ENABLED": "true",
        "SEED_PICK_AND_PLACE_DATA": "false",
        "NEO4J_URI": os.environ["SOPHIA_EXPERIENCE_TEST_URI"],
        "NEO4J_USER": os.environ["SOPHIA_EXPERIENCE_TEST_USER"],
        "NEO4J_PASSWORD": os.environ["SOPHIA_EXPERIENCE_TEST_PASSWORD"],
        "MEDIA_STORAGE_ROOT": str(tmp_path / "media"),
    }.items():
        monkeypatch.setenv(name, value)

    order = []
    active = None

    class BorrowedHCG(api.HCGClient):
        database = "neo4j"

        def __init__(self, **kwargs):
            self.driver = driver
            with driver.session(database=self.database) as session:
                session.run("CREATE (:Node {uuid:$id})", id=life).consume()

        def close(self):
            with driver.session(database=self.database) as session:
                repaired = session.run(
                    "MATCH (n:Node {uuid:$id}) WITH n, n.confidence AS score "
                    "DELETE n RETURN score",
                    id=life,
                ).single(strict=True)
                assert repaired["score"] == 0.5
                state = session.run(
                    "MATCH (l:SophiaMemoryLife {life_id:$life}) "
                    "MATCH (c:SophiaMemoryCheckpoint {life_id:$life,generation:l.checkpoint_generation}) "
                    "RETURN l.writer_id AS writer, c.sequence AS sequence",
                    life=life,
                ).single(strict=True)
            assert state["writer"] is None and state["sequence"] == 1
            if with_body:
                with driver.session(database=self.database) as session:
                    body = session.run(
                        "MATCH (l:SophiaMemoryLife {life_id:$name}) RETURN l.writer_id AS writer",
                        name=body_life,
                    ).single(strict=True)
                assert body["writer"] is None
            order.append("hcg-close-after-checkpoint")

    class IdleWorker:
        def __init__(self, **kwargs):
            self.stopping = asyncio.Event()

        async def start(self):
            await self.stopping.wait()

        def stop(self):
            self.stopping.set()

    class CheckingScheduler(IdleWorker):
        async def stop(self):
            active.state.experience_coordinator.ensure_ready()
            order.append("maintenance-drained-with-memory-active")
            super().stop()

    monkeypatch.setattr(api, "MaintenanceScheduler", CheckingScheduler)

    class CheckingProposalWorker(IdleWorker):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            assert active.state.experience_coordinator.life_id == life
            assert kwargs["coordinator"] is active.state.delivery_coordinator
            assert kwargs["graph_queue"].redis is kwargs["queue"].redis
            order.append("proposal-created-after-restore")

        async def start(self):
            assert active.state.experience_coordinator.life_id == life
            order.append("proposal-started-after-restore")
            await super().start()

        def stop(self):
            order.append("proposal-stopped")
            super().stop()

    def queue(*args, **kwargs):
        return SimpleNamespace(pending_count=lambda: 0, redis=object())

    def no_op(*args, **kwargs):
        return None

    monkeypatch.setattr(api, "HCGClient", BorrowedHCG)
    monkeypatch.setattr(api, "load_kg_from_hcg", lambda _client: api.KnowledgeGraph())
    monkeypatch.setattr(api, "setup_service_telemetry", no_op)
    monkeypatch.setattr(api, "flush_telemetry", no_op)
    monkeypatch.setattr(api, "FeedbackQueue", queue)
    monkeypatch.setattr(api, "FeedbackDispatcher", no_op)
    monkeypatch.setattr(api, "FeedbackWorker", IdleWorker)
    monkeypatch.setattr(queue_module, "ProposalQueue", queue)
    monkeypatch.setattr(worker_module, "ProposalWorker", CheckingProposalWorker)
    monkeypatch.setattr(
        milvus,
        "HCGMilvusSync",
        lambda **kwargs: SimpleNamespace(
            connect=no_op, ensure_collection=no_op, disconnect=no_op
        ),
    )
    monkeypatch.setattr(
        api, "EventBus", lambda *args, **kwargs: SimpleNamespace(close=no_op)
    )
    monkeypatch.setattr(
        redis, "from_url", lambda *args, **kwargs: SimpleNamespace(close=no_op)
    )
    monkeypatch.setattr(api, "ProposalProcessor", lambda **kwargs: object())

    experience = Experience(
        life_id=life,
        event_id="lifespan-observation",
        conversation_id="conversation",
        request_id="request",
        kind=ExperienceKind.OBSERVATION,
        source="Hermes",
        role="user",
        occurred_at=datetime(2026, 12, 22, tzinfo=timezone.utc),
        content_json=canonical_json({"text": "A remembered request."}),
    )
    cue = torch.randn(
        (1, 2048), generator=torch.Generator().manual_seed(232), dtype=torch.complex64
    )
    active = api.create_app()
    async with active.router.lifespan_context(active):
        await asyncio.sleep(0)
        coordinator = active.state.experience_coordinator
        if with_body:
            result = await active.state.body_memories.recall()
            assert result[life].status == "no_match"
        else:
            assert active.state.body_memories is None
        receipt = coordinator.admit(experience, cue)
        assert coordinator.recall(cue)[0].receipt == receipt
        with driver.session(database="neo4j") as session:
            saved = session.run(
                "MATCH (l:SophiaMemoryLife {life_id:$life}) RETURN l.checkpoint_generation AS checkpoint",
                life=life,
            ).single(strict=True)
            assert saved["checkpoint"] is None
    assert active.state.experience_coordinator is None
    assert active.state.body_memories is None

    active = api.create_app()
    async with active.router.lifespan_context(active):
        await asyncio.sleep(0)
        coordinator = active.state.experience_coordinator
        [decoded] = coordinator.recall(cue)
        assert decoded.experience == experience and decoded.receipt == receipt
        assert torch.equal(decoded.cues, cue)
        assert coordinator.admit(experience, cue) == receipt
    assert active.state.experience_coordinator is None
    assert (
        order
        == [
            "proposal-created-after-restore",
            "proposal-started-after-restore",
            "proposal-stopped",
            "maintenance-drained-with-memory-active",
            "hcg-close-after-checkpoint",
        ]
        * 2
    )
