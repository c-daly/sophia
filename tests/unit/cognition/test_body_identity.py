"""A new lease may resume only the configured body’s own measurements."""

import pytest

from sophia.cognition.body_experience import BodyEffectLoop, action_cue
from sophia.cognition.continuing_memory import ContinuingMemory
from tests.unit.cognition.test_continuing_memory import (
    BodyDouble,
    JournalDouble,
    coordinator,
)

pytestmark = pytest.mark.unit


class NamedBody(BodyDouble):
    name = "Skala"
    session = "first"

    def describe(self):
        return {**super().describe(), "body_id": self.name, "entity_id": self.session}


@pytest.mark.parametrize(
    "bad", [None, "", " ", " Skala", "Skala\n", 7, "skala", "MIRA"]
)
def test_wrong_body_cannot_use_named_memory(bad):
    journal = JournalDouble("body:Skala")
    memory = ContinuingMemory(journal, journal.life_id)
    body = NamedBody(journal)
    body.name = bad
    try:
        with pytest.raises(ValueError):
            BodyEffectLoop(coordinator(memory), body)
        with pytest.raises(ValueError):
            BodyEffectLoop(coordinator(memory), BodyDouble(journal))
        assert not journal.entries
    finally:
        memory.close()


def test_reconnect_preserves_original_session_and_rejects_rebinding():
    journal = JournalDouble("body:Skala")
    memory = ContinuingMemory(journal, journal.life_id)
    command = {"pulse": [0.5]}
    try:
        body = NamedBody(journal)
        loop = BodyEffectLoop(coordinator(memory), body)
        result = loop.execute(command, decision={})
        body.name = "MIRA"
        with pytest.raises(ValueError):
            loop.execute(command, decision={})
        assert len(body.commands) == 1
        assert memory.sequence == 2
    finally:
        memory.close()

    reopened = ContinuingMemory(journal, journal.life_id)
    try:
        other = NamedBody(journal)
        other.session = "second"
        loop = BodyEffectLoop(coordinator(reopened), other)
        assert loop.predict(command)["events"] == [result["event_id"]]
        event = loop.memory.recall(action_cue(loop.interface, command))[0].experience
        assert event.conversation_id == "first"
        assert event.content["body_id"] == "Skala"
        assert not other.commands
    finally:
        reopened.close()
