"""Actual Cliste retention with a bounded, independently controlled Hermes peer."""

import asyncio
from dataclasses import replace
from datetime import timedelta
from threading import Event
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from logos_events.language import (
    LanguageRealizationRequest,
    assistant_output_id,
    first_decision_id,
    followup_output_id,
    user_generation,
    user_observation_id,
)

from sophia.api.conversations import TranscriptReads, router
from sophia.cognition.continuing_memory import ContinuingMemory
from sophia.cognition.conversation_transcript import ConversationTranscript
from sophia.cognition.experience_store import AdmissionInProgress, JournalReadPage
from sophia.cognition.followup_communication import FollowupCommunicationSelector
from sophia.cognition.followup_realization import FollowupCommunicationWorker
from sophia.cognition.language_decisions import LanguageDecisionPublisher
from sophia.ingestion.conversation_delivery import ConversationDeliveryCoordinator
from test_followup_communication import foreground
from test_language_decisions import (
    CONVERSATION,
    LIFE,
    OBSERVED_AT,
    REQUEST,
    USER_EVENT,
    InspectableJournal,
    ProjectionDouble,
    coordinator,
    new_decision,
    observation,
)

pytestmark = pytest.mark.unit


class DeliveryJournal(InspectableJournal):
    """Retain metadata and exercise the store's bounded completed queries."""

    def __init__(self):
        super().__init__()
        self.metadata = {}

    def append(self, life_id, writer_id, event_id, payload, metadata=None):
        if event_id not in self.metadata:
            self.metadata[event_id] = metadata.properties() if metadata else {}
        return super().append(life_id, writer_id, event_id, payload, metadata)

    def _record(self, entry):
        return replace(super()._record(entry), properties=self.metadata[entry.event_id])

    def _page(self, entries, completed, limit):
        return JournalReadPage(
            tuple(self._record(e) for e in entries[:limit]),
            completed,
            entries[limit - 1].sequence if len(entries) > limit else None,
        )

    @property
    def completed(self):
        return sum(entry.receipt is not None for entry in self.entries)

    def inspect_pending_followups(self, life_id, *, after_sequence=0, limit=16):
        assert life_id == LIFE
        completed_ids = {entry.event_id for entry in self.entries[: self.completed]}
        pending = [
            entry
            for entry in self.entries[: self.completed]
            if entry.sequence > after_sequence
            and self.metadata[entry.event_id].get("role") == "followup_communication"
            and followup_output_id(entry.event_id) not in completed_ids
        ]
        return self._page(pending, self.completed, limit)

    def inspect_conversation_messages(
        self, life_id, conversation_id, *, after_sequence=0, limit=50
    ):
        assert life_id == LIFE
        if after_sequence > self.completed:
            raise ValueError("conversation cursor exceeds completed history")

        def matches(entry):
            metadata = self.metadata[entry.event_id]
            return (
                entry.sequence > after_sequence
                and metadata.get("conversation_id") in (None, conversation_id)
                and metadata.get("source") in (None, "hermes")
                and (
                    metadata.get("role") is None
                    or metadata.get("experience_kind") is None
                    or (metadata["role"], metadata["experience_kind"])
                    in (("user", "observation"), ("assistant", "output"))
                )
            )

        return self._page(
            [entry for entry in self.entries[: self.completed] if matches(entry)],
            self.completed,
            limit,
        )


class ControlledRenderer:
    """Only the transport/renderer boundary is controlled in these owner tests."""

    def __init__(self):
        self.requests = []
        self.mode = "valid"
        self.text = "A realized statement about Rivo and Telic — “exact wording”."

    def __call__(self, request):
        assert request.url.path == "/language/realize"
        assert request.headers["Authorization"] == "Bearer fixture-token"
        body = LanguageRealizationRequest.model_validate_json(request.content)
        decision = body.selected_decision()
        self.requests.append(body.decision_json)
        if self.mode == "offline":
            raise httpx.ConnectError("peer unavailable", request=request)
        return httpx.Response(
            200,
            json={
                "version": 1,
                "decision_id": decision.decision_id,
                "decision_digest": (
                    "a" * 64 if self.mode == "wrong_digest" else decision.digest()
                ),
                "renderer_version": "fixture-renderer-v1",
                "text": self.text,
            },
        )


@pytest.fixture(params=["output", "decision"])
def selected(request):
    journal = DeliveryJournal()
    memory = ContinuingMemory(journal, LIFE)
    service = coordinator(memory)
    cache = ProjectionDouble(journal)
    publisher = LanguageDecisionPublisher(service, journal, cache)
    selector = FollowupCommunicationSelector(service, publisher)
    intake = ConversationDeliveryCoordinator(service, None, followup_selector=selector)
    support = service.admit(
        observation(
            "earlier",
            "earlier-request",
            "Rivo follows Telic.",
            OBSERVED_AT - timedelta(seconds=5),
        )
    )
    origin = service.admit(
        observation(USER_EVENT, REQUEST, "Whom does Rivo follow?", OBSERVED_AT)
    )
    decision = new_decision(support, origin)
    cache.fail = True
    if request.param == "output":
        assert (
            intake.process_message(foreground()).followup_communication.status
            == "awaiting_decision"
        )
        publisher.publish(decision)
        result = selector.consider_turn(CONVERSATION, REQUEST)
    else:
        publisher.publish(decision)
        result = intake.process_message(foreground()).followup_communication
    assert result.status == "selected" and memory.sequence == 5
    try:
        yield journal, memory, service, cache, selector, decision, result.action
    finally:
        memory.close()


def worker(service, journal, selector):
    return FollowupCommunicationWorker(
        service,
        journal,
        selector,
        hermes_url="http://fixture",
        hermes_token="fixture-token",
    )


async def test_realized_utterance_replays_once_after_peer_recovery(selected):
    journal, memory, service, cache, selector, decision, action = selected
    dispatcher = worker(service, journal, selector)
    transcript = ConversationTranscript(service, journal)
    before = transcript.page(CONVERSATION, limit=2)
    assert before.has_more and before.through_sequence == 5
    last = transcript.page(CONVERSATION, after_sequence=before.next_sequence)
    assert len(last.messages) == 1 and last.next_sequence == 5
    assert last.messages[0].kind == "foreground"
    renderer = ControlledRenderer()
    async with httpx.AsyncClient(transport=httpx.MockTransport(renderer)) as client:
        renderer.mode = "offline"
        assert await dispatcher.run_once(client) == 0
        assert transcript.page(CONVERSATION, after_sequence=5).messages == ()
        renderer.mode = "wrong_digest"
        assert await dispatcher.run_once(client) == 0
        assert memory.sequence == 5
        renderer.mode = "valid"
        assert await dispatcher.run_once(client) == 1
        assert await dispatcher.run_once(client) == 0
    assert renderer.requests == [decision.canonical_json()] * 3
    page = transcript.page(CONVERSATION, after_sequence=5)
    assert page.through_sequence == page.next_sequence == memory.sequence == 6
    assert not page.has_more and len(page.messages) == 1
    message = page.messages[0]
    assert message.event_id == followup_output_id(action.action_id)
    assert message.role == "assistant" and message.kind == "followup"
    assert message.request_id == REQUEST and message.conversation_id == CONVERSATION
    assert message.action_id == action.action_id
    assert message.decision_id == decision.decision_id
    assert message.decision_digest == decision.digest()
    assert message.text == renderer.text
    assert transcript.page("unrelated").messages == ()
    memory.close()
    reopened = ContinuingMemory(journal, LIFE)
    try:
        restored_service = coordinator(reopened)
        restored_publisher = LanguageDecisionPublisher(restored_service, journal, cache)
        restored_selector = FollowupCommunicationSelector(
            restored_service, restored_publisher
        )
        restored_dispatcher = worker(restored_service, journal, restored_selector)
        async with httpx.AsyncClient(transport=httpx.MockTransport(renderer)) as client:
            assert await restored_dispatcher.run_once(client) == 0
        assert len(renderer.requests) == 3
        assert (
            ConversationTranscript(restored_service, journal).page(
                CONVERSATION, after_sequence=5
            )
            == page
        )
    finally:
        reopened.close()


@pytest.mark.parametrize(
    "failure", ["after_append", "before_complete", "after_complete"]
)
async def test_partial_output_recovers_without_rerender(selected, failure):
    journal, memory, service, _, selector, _, action = selected
    renderer = ControlledRenderer()
    dispatcher = worker(service, journal, selector)
    journal.fail = failure
    async with httpx.AsyncClient(transport=httpx.MockTransport(renderer)) as client:
        assert await dispatcher.run_once(client) == 0
        assert not memory.available
        assert len(journal.entries) == 6
        original = journal.entries[-1]
        # The next attempt restores the exact bytes even if the first receipt
        # was committed and pending selection no longer includes the action.
        assert await dispatcher.run_once(client) == 0
    assert len(renderer.requests) == 1
    assert memory.sequence == 6 and journal.entries[-1].receipt is not None
    assert journal.entries[-1].payload == original.payload
    assert journal.entries[-1].event_id == followup_output_id(action.action_id)
    assert (
        ConversationTranscript(service, journal)
        .page(CONVERSATION, after_sequence=5)
        .messages[0]
        .text
        == renderer.text
    )


async def test_legacy_candidates_advance_cursor_without_leaking_unrelated_scope(
    selected,
):
    journal, _, service, _, _, _, _ = selected
    unrelated = observation(
        user_observation_id("other", "new"),
        "new",
        "A separate conversation.",
        OBSERVED_AT,
    ).model_copy(update={"conversation_id": "other"})
    receipt = service.admit(unrelated)
    next_message = service.admit(
        observation("third", "next", "Same conversation.", OBSERVED_AT)
    )
    journal.metadata[receipt.event_id] = {}  # Historical admission without an index.
    transcript = ConversationTranscript(service, journal)
    skipped = transcript.page(CONVERSATION, after_sequence=5, limit=1)
    assert skipped.messages == () and skipped.has_more
    assert skipped.next_sequence == receipt.sequence
    limited = transcript.page(CONVERSATION, after_sequence=5, time_budget=0.0)
    assert limited == skipped
    page = transcript.page(CONVERSATION, after_sequence=skipped.next_sequence, limit=1)
    assert page.messages[0].event_id == next_message.event_id
    assert not page.has_more and page.next_sequence == next_message.sequence


async def test_verified_prefix_resumes_before_a_followup(selected):
    journal, _, service, _, _, _, _ = selected
    transcript = ConversationTranscript(service, journal)
    expected = transcript.page(CONVERSATION)
    after = 0
    messages = []
    while True:
        page = transcript.page(CONVERSATION, after_sequence=after, time_budget=0.0)
        assert page.through_sequence == expected.through_sequence
        assert page.next_sequence > after
        assert len(page.messages) == 1
        messages.extend(page.messages)
        after = page.next_sequence
        if not page.has_more:
            break
        assert after == page.messages[-1].sequence
    assert tuple(messages) == expected.messages
    assert after == expected.through_sequence
    assert not transcript.page(CONVERSATION, after_sequence=after).messages


@pytest.mark.parametrize("prior_speech", [True, False])
async def test_handoff_after_new_speech_cannot_end_at_an_old_snapshot(
    prior_speech, monkeypatch
):
    journal = DeliveryJournal()
    memory = ContinuingMemory(journal, LIFE)
    service = coordinator(memory)
    transcript = ConversationTranscript(service, journal)
    reads = TranscriptReads(transcript)
    ready, release = Event(), Event()
    page = transcript.page
    cursors = []

    def hold_first(*args, **kwargs):
        result = page(*args, **kwargs)
        cursors.append(kwargs["after_sequence"])
        if len(cursors) == 1:
            ready.set()
            assert release.wait(5)
        return result

    monkeypatch.setattr(transcript, "page", hold_first)
    monkeypatch.setattr("sophia.api.conversations._POLL_BUDGET", 4)
    try:
        if prior_speech:
            service.admit(observation("old", "one", "First.", OBSERVED_AT))
        initial = asyncio.create_task(reads.poll(CONVERSATION, 0, 100))
        assert await asyncio.to_thread(ready.wait, 3)
        initial.cancel()
        with pytest.raises(asyncio.CancelledError):
            await initial
        release.set()
        async with asyncio.timeout(2):
            while not reads._expirations:
                await asyncio.sleep(0.005)
        latest = service.admit(observation("new", "two", "Correction.", OBSERVED_AT))
        result = await reads.poll(CONVERSATION, 0, 100)
        assert result.through_sequence == latest.sequence
        messages = list(result.messages)
        if prior_speech:
            assert result.has_more and result.next_sequence == 1
            result = await reads.poll(CONVERSATION, result.next_sequence, 100)
            messages.extend(result.messages)
        assert not result.has_more and result.next_sequence == latest.sequence
        assert [m.event_id for m in messages] == (
            ["old", "new"] if prior_speech else ["new"]
        )
        assert cursors == [0, int(prior_speech)]
    finally:
        release.set()
        await reads.close()
        memory.close()


async def test_verified_page_survives_an_overlapping_admission(selected, monkeypatch):
    journal, _, service, *_ = selected
    transcript = ConversationTranscript(service, journal)
    reads = TranscriptReads(transcript)
    verified, writing, release = Event(), Event(), Event()
    message, complete = transcript._message, journal.complete
    decoded = []

    def finish_decode(*args):
        result = message(*args)
        decoded.append(result)
        verified.set()
        assert writing.wait(5)
        return result

    def pause_commit(*args, **kwargs):
        writing.set()
        assert release.wait(5)
        return complete(*args, **kwargs)

    monkeypatch.setattr(transcript, "_message", finish_decode)
    monkeypatch.setattr(journal, "complete", pause_commit)
    monkeypatch.setattr("sophia.api.conversations._POLL_BUDGET", 5)
    poll = asyncio.create_task(reads.poll(CONVERSATION, 0, 1))
    assert await asyncio.to_thread(verified.wait, 3)
    admission = asyncio.create_task(
        asyncio.to_thread(
            service.admit, observation("third", "next", "Still here.", OBSERVED_AT)
        )
    )
    try:
        with pytest.raises(AdmissionInProgress):
            await poll
    finally:
        release.set()
        await admission

    page = await reads.poll(CONVERSATION, 0, 1)
    assert page.messages == (decoded[0],)
    assert len(decoded) == 1
    await reads.close()


async def test_chat_poll_during_admission_retries_only_while_writer_is_busy(
    selected, monkeypatch
):
    journal, memory, service, *_ = selected
    entered, release = Event(), Event()
    original = journal.complete

    def pause_commit(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(journal, "complete", pause_commit)
    monkeypatch.setenv("SOPHIA_API_TOKEN", "owner-fixture")
    app = FastAPI()
    app.include_router(router)
    reads = TranscriptReads(ConversationTranscript(service, journal))
    app.state.conversation_transcript = reads
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://fixture",
        headers={"Authorization": "Bearer owner-fixture"},
    ) as client:

        async def poll():
            return await client.get(
                "/conversations/messages",
                params={"conversation_id": CONVERSATION, "after_sequence": 5},
            )

        admission = asyncio.create_task(
            asyncio.to_thread(
                service.admit, observation("third", "next", "Still here.", OBSERVED_AT)
            )
        )
        try:
            assert await asyncio.to_thread(entered.wait, 3)
            assert not memory.available
            pending = await poll()
            assert pending.status_code == 503
            assert pending.headers.get("Retry-After") == "1"
            with monkeypatch.context() as lost:
                lost.setattr(memory, "_lease_healthy", False)
                unavailable = await poll()
                assert unavailable.status_code == 503
                assert "Retry-After" not in unavailable.headers
        finally:
            release.set()
            receipt = await admission

        ready = await poll()
        assert ready.status_code == 200
        assert [m["event_id"] for m in ready.json()["messages"]] == [receipt.event_id]
        # An interrupted admission can leave recovery pending with no active writer.
        with monkeypatch.context() as interrupted:
            interrupted.setattr(memory, "_dirty", True)
            unavailable = await poll()
            assert unavailable.status_code == 503
            assert "Retry-After" not in unavailable.headers
        await reads.close()


async def test_authenticated_transcript_endpoint_and_scope(selected, monkeypatch):
    _, _, service, _, _, _, _ = selected
    journal = selected[0]
    monkeypatch.setenv("SOPHIA_API_TOKEN", "owner-fixture")
    app = FastAPI()
    app.include_router(router)
    app.state.conversation_transcript = TranscriptReads(
        ConversationTranscript(service, journal)
    )
    app.state.graph_startup = SimpleNamespace(phase="warming_up")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://fixture"
    ) as client:
        params = {"conversation_id": CONVERSATION}
        response = await client.get("/conversations/messages", params=params)
        assert response.status_code in {401, 403}
        headers = {"Authorization": "Bearer owner-fixture"}
        response = await client.get(
            "/conversations/messages", params=params, headers=headers
        )
        assert response.status_code == 200
        assert response.headers["X-Sophia-Graph-Startup"] == "warming_up"
        assert [row["role"] for row in response.json()["messages"]] == [
            "user",
            "user",
            "assistant",
        ]
        response = await client.get(
            "/conversations/messages",
            params={**params, "life_id": "inactive"},
            headers=headers,
        )
        assert response.status_code == 409
        response = await client.get(
            "/conversations/messages",
            params={**params, "after_sequence": 999},
            headers=headers,
        )
        assert response.status_code == 422
        app.state.graph_startup.phase = "ready"
        app.state.conversation_transcript = None
        response = await client.get(
            "/conversations/messages", params=params, headers=headers
        )
        assert response.status_code == 503
        assert response.headers["X-Sophia-Graph-Startup"] == "ready"


async def test_worker_cancellation_joins_owner_admission(selected, monkeypatch):
    journal, memory, service, _, selector, _, _ = selected
    renderer = ControlledRenderer()
    dispatcher = worker(service, journal, selector)
    entered = Event()
    release = Event()
    original = dispatcher._retain_output

    def retain(*args):
        entered.set()
        assert release.wait(5)
        return original(*args)

    monkeypatch.setattr(dispatcher, "_retain_output", retain)
    async with httpx.AsyncClient(transport=httpx.MockTransport(renderer)) as client:
        task = asyncio.create_task(dispatcher.run_once(client))
        try:
            assert await asyncio.to_thread(entered.wait, 3)
            task.cancel()
            await asyncio.sleep(0.02)
            assert not task.done()
        finally:
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
    assert memory.sequence == 6


async def test_pending_peer_call_does_not_hold_the_continuing_owner(selected):
    journal, memory, service, _, selector, _, _ = selected
    controlled = ControlledRenderer()
    entered = asyncio.Event()
    release = asyncio.Event()

    async def blocked_renderer(request):
        entered.set()
        await release.wait()
        return controlled(request)

    dispatcher = worker(service, journal, selector)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(blocked_renderer)
    ) as client:
        task = asyncio.create_task(dispatcher.run_once(client))
        try:
            await asyncio.wait_for(entered.wait(), timeout=5)
            next_message = await asyncio.wait_for(
                asyncio.to_thread(
                    service.admit,
                    observation(
                        "foreground-next",
                        "next-request",
                        "A new user input.",
                        OBSERVED_AT,
                    ),
                ),
                timeout=5,
            )
            assert next_message.sequence == memory.sequence == 6
            assert not task.done()
        finally:
            release.set()
        assert await task == 1
    assert memory.sequence == 7
    messages = (
        ConversationTranscript(service, journal)
        .page(CONVERSATION, after_sequence=5)
        .messages
    )
    assert [message.kind for message in messages] == ["foreground", "followup"]


async def test_pending_cursor_rotates_past_a_temporarily_unrealizable_action(selected):
    journal, _, service, cache, selector, decision, first_action = selected
    publisher = LanguageDecisionPublisher(service, journal, cache)
    intake = ConversationDeliveryCoordinator(service, None, followup_selector=selector)
    second_request = "later-request"
    received = OBSERVED_AT + timedelta(seconds=5)
    second_user = user_observation_id(CONVERSATION, second_request)
    origin = service.admit(
        observation(second_user, second_request, "Whom again?", received)
    )
    generation = user_generation(CONVERSATION, second_request, received)
    second_decision = decision.model_copy(
        update={
            "request_id": second_request,
            "user_event_id": second_user,
            "user_generation": generation,
            "decision_id": first_decision_id(
                LIFE, CONVERSATION, second_request, generation
            ),
            "based_on_sequence": origin.sequence,
            "decided_at": received,
        }
    )
    publisher.publish(second_decision)
    timestamp = (received + timedelta(seconds=1)).isoformat()
    result = intake.process_message(
        foreground(
            request_id=second_request,
            event_id=assistant_output_id(CONVERSATION, second_request),
            related=(second_user,),
            occurred_at=timestamp,
            produced_at=timestamp,
            created_at=timestamp,
        )
    ).followup_communication
    assert result.status == "selected"
    controlled = ControlledRenderer()
    blocked_id = decision.decision_id

    def selective_renderer(request):
        selected_decision = LanguageRealizationRequest.model_validate_json(
            request.content
        ).selected_decision()
        if selected_decision.decision_id == blocked_id:
            return httpx.Response(503)
        return controlled(request)

    dispatcher = FollowupCommunicationWorker(
        service,
        journal,
        selector,
        hermes_url="http://fixture",
        hermes_token="fixture-token",
        batch_size=1,
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(selective_renderer)
    ) as client:
        assert await dispatcher.run_once(client) == 0
        assert await dispatcher.run_once(client) == 1
        blocked_id = None
        assert await dispatcher.run_once(client) == 1
        assert await dispatcher.run_once(client) == 0
    outputs = [
        message
        for message in ConversationTranscript(service, journal)
        .page(CONVERSATION)
        .messages
        if message.kind == "followup"
    ]
    assert [message.action_id for message in outputs] == [
        result.action.action_id,
        first_action.action_id,
    ]
