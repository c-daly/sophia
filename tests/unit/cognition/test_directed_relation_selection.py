"""Distinguish unresolved graph reads from a successfully empty lookup."""

from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import pytest
from logos_events.language import user_generation, user_observation_id
from neo4j.exceptions import ServiceUnavailable

from sophia.cognition.continuing_memory import ContinuingMemory
from sophia.cognition.directed_relation_selection import DirectedRelationSelector
from test_continuing_memory import coordinator
from test_language_decisions import (
    CONVERSATION,
    LIFE,
    REQUEST,
    InspectableJournal,
    observation,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("case", ["unavailable", "overflow"])
def test_incomplete_snapshot_defers_and_exact_retry_keeps_decision(case, monkeypatch):
    journal = InspectableJournal()
    memory = ContinuingMemory(journal, LIFE)
    service = coordinator(memory)
    selector = DirectedRelationSelector(Mock(), "neo4j", service, journal)
    received = datetime.now(UTC) - timedelta(seconds=1)
    try:
        basis = service.admit(
            observation(
                user_observation_id(CONVERSATION, REQUEST),
                REQUEST,
                "Which relation?",
                received,
            )
        )
        if case == "unavailable":
            query = Mock(side_effect=ServiceUnavailable("controlled graph outage"))
        else:
            query = Mock(return_value=[{}] * 17)
        monkeypatch.setattr(selector, "_query", query)
        intent = dict(
            anchor_uuid="node-source",
            relation="RELATION",
            direction="outgoing",
            conversation_id=CONVERSATION,
            request_id=REQUEST,
            user_generation=user_generation(CONVERSATION, REQUEST, received),
            basis=basis,
        )
        selection = selector.select(**intent)
        assert selection.act.kind == "defer"
        assert not selection.evidence
        assert service.readback(selection.basis).experience.content["status"] == case
        query.side_effect = None
        query.return_value = [{"anchor": "node-source", "properties": None}]
        assert selector.select(**intent) == selection
        query.assert_called_once()
        assert len(journal.entries) == 2
    finally:
        memory.close()
