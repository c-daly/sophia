"""The offline report must use the original forecast and verified feedback."""

from dataclasses import replace
from datetime import datetime, timezone
from unittest.mock import Mock

import pytest

from sophia.cognition.experience import Experience, ExperienceKind
from sophia.cognition.experience_store import (
    CorruptExperienceStore,
    JournalReadPage,
    JournalReadRecord,
    Neo4jExperienceStore,
)
from sophia.cognition.goal_evaluation import Appraisal, Feedback, Shadow
from sophia.cognition.reliability import forecast
from sophia.cognition.reliability_report import Scores, report
from tests.unit.cognition.test_goal_recall import life  # noqa: F401

pytestmark = pytest.mark.unit


def test_scoring_uses_paired_denominators_and_counts_missing_outcomes():
    decision = Appraisal(
        present={"before": True},
        wanted={"ok": True},
        choice={"op": "try"},
        reply=1,
    )
    scores = Scores()
    scores.add(Feedback(decision=decision, observed={"ok": True}))
    scores.add(Feedback(decision=decision, observed={"ok": True}, teacher="oracle"))
    decision.shadow = Shadow(actor_positive=None, forecast=forecast(1, []))
    scores.add(Feedback(decision=decision, observed={"ok": True}))
    decision.shadow = Shadow(
        actor_positive=False, forecast=forecast(1, [(1, True)] * 4 + [(1, False)] * 2)
    )
    scores.add(Feedback(decision=decision, observed={"unknown": False}))
    scores.add(Feedback(decision=decision, observed={"ok": False}))
    scores.add(Feedback(decision=decision, observed={"ok": True}))
    assert scores.reviewed == 6
    assert (
        scores.oracle
        == scores.without_shadow
        == scores.abstained
        == scores.unresolved
        == 1
    )
    assert scores.correct == scores.wrong == 1
    for other in (scores.critic, scores.context_counts, scores.same_signal_counts):
        assert other.paired == 2
        assert other.shadow_only_correct == other.other_only_correct == 1
    assert scores.actor_sign.both_correct == scores.actor_sign.both_wrong == 1


def test_report_reads_completed_pages_without_pursuing_a_new_goal(life):  # noqa: F811
    actor = life.critic
    for i, choice in enumerate(
        ({"action": "toggle"}, {"wanted": {"switch": "on"}}, {"action": "toggle"})
    ):
        decision = actor.judge({"switch": "off"}, {"ok": True}, choice)
        # Keep the critic's reply stable, regardless of its initial random tie.
        actor.review(decision, {"ok": decision.reply == 1}, execution_id=f"private-{i}")
    store = Mock(spec=Neo4jExperienceStore)
    entries = [
        JournalReadRecord(row.sequence, row.event_id, {}, row.receipt, row.payload)
        for row in life.memory._memory._store.entries
    ]
    store.inspect_page.side_effect = [
        JournalReadPage(tuple(entries[:2]), 4, 2),
        JournalReadPage(
            (entries[2], replace(entries[2], sequence=4, receipt=None)), 4, None
        ),
    ]
    summary = report(store, life.memory.life_id)
    assert "private" not in str(summary)
    assert summary["pending_rows"] == 1
    assert summary["actions"]["reviewed"] == 2
    assert summary["actions"]["correct"] == 1
    assert summary["actions"]["abstained"] == 1
    assert summary["actions"]["critic"]["both_correct"] == 1
    assert summary["actions"]["actor_sign"]["both_correct"] == 1
    assert summary["adoptions"]["abstained"] == 1
    assert store.inspect_page.call_args.kwargs == dict(
        roles=("action_feedback",),
        include_payload=True,
        after_sequence=2,
        high_watermark=4,
    )
    assert len(store.method_calls) == 2
    assert len(life.memory._memory._store.entries) == 3

    swapped = replace(entries[0], receipt=entries[1].receipt)
    store.inspect_page.side_effect = [JournalReadPage((swapped,), 4, None)]
    with pytest.raises(CorruptExperienceStore):
        report(store, life.memory.life_id)
    store.inspect_page.side_effect = [None]
    with pytest.raises(ValueError, match="unknown memory life"):
        report(store, life.memory.life_id)


def test_invalid_feedback_error_hides_content(life):  # noqa: F811
    memory = life.memory
    memory.admit(
        Experience(
            life_id=memory.life_id,
            event_id="event",
            conversation_id="session",
            request_id="request",
            kind=ExperienceKind.OBSERVATION,
            source="sophia",
            role="action_feedback",
            occurred_at=datetime.now(timezone.utc),
            content_json='{"decision":"private"}',
        )
    )
    (entry,) = memory._memory._store.entries
    row = JournalReadRecord(
        entry.sequence, entry.event_id, {}, entry.receipt, entry.payload
    )
    store = Mock(spec=Neo4jExperienceStore)
    store.inspect_page.return_value = JournalReadPage((row,), entry.sequence, None)
    with pytest.raises(
        CorruptExperienceStore, match="^invalid action feedback$"
    ) as exc:
        report(store, memory.life_id)
    assert exc.value.__suppress_context__
