"""The manual inspection view shares the CLI's decision-time replay."""

from unittest.mock import Mock

from fastapi.testclient import TestClient
import pytest

from sophia.api.app import create_app
from sophia.cognition.experience_store import (
    CorruptExperienceStore,
    JournalReadPage,
    JournalReadRecord,
    Neo4jExperienceStore,
)
from sophia.cognition.inspection import CognitiveInspector
from sophia.cognition.reliability_report import report
from tests.unit.cognition.test_goal_recall import life  # noqa: F401

pytestmark = pytest.mark.unit

PATH = "/diagnostics/cognition/forecasts"
AUTH = {"Authorization": "Bearer forecast-test"}


@pytest.fixture
def inspector(monkeypatch):
    monkeypatch.setenv("SOPHIA_API_TOKEN", "forecast-test")
    monkeypatch.setenv("SOPHIA_MEMORY_LIFE_ID", "test-life")
    app = create_app()
    store = Mock(spec=Neo4jExperienceStore)
    app.state.cognitive_inspector = CognitiveInspector(store, None)
    return TestClient(app), store


def test_range_preserves_history(inspector, life, monkeypatch):  # noqa: F811
    client, store = inspector
    assert client.get(PATH).status_code in (401, 403)
    for params in ({"start_sequence": 0}, {"start_sequence": 4, "end_sequence": 2}):
        assert client.get(PATH, headers=AUTH, params=params).status_code == 422
    store.inspect_page.assert_not_called()
    args = ({"private": "scene"}, {"lit": True}, {"action": "press"})
    first = life.critic.judge(*args)
    for i, decision in enumerate((first, first)):
        life.critic.review(
            decision, {"lit": decision.reply == 1}, execution_id=f"secret-{i}"
        )
    latest = life.critic.judge(*args)
    life.critic.review(latest, {"lit": latest.reply != 1}, execution_id="secret-last")
    entries = tuple(
        JournalReadRecord(row.sequence, row.event_id, {}, row.receipt, row.payload)
        for row in life.memory._memory._store.entries
    )
    store.inspect_page.return_value = JournalReadPage(entries, 3, None)
    response = client.get(PATH, headers=AUTH, params={"life_id": life.memory.life_id})
    assert response.status_code == 200
    assert "secret" not in response.text and "private" not in response.text
    data = response.json()
    assert data["life_id"] == life.memory.life_id
    rows = data["reviews"]
    assert [row["status"] for row in rows] == ["abstained", "abstained", "wrong"]
    assert rows[-1]["support"] == 2
    assert rows[-1]["prediction"] != rows[-1]["actual"]
    assert "prediction" not in rows[0]
    assert report(store, life.memory.life_id)["actions"]["wrong"] == 1
    for start, end in ((1, 2), (3, 3)):
        store.inspect_page.side_effect = [
            JournalReadPage(entries[:2], 3, 2),
            JournalReadPage(entries[2:], 3, None),
        ]
        selected = client.get(
            PATH,
            headers=AUTH,
            params={
                "life_id": life.memory.life_id,
                "start_sequence": start,
                "end_sequence": end,
            },
        )
        assert selected.json()["reviews"] == rows[start - 1 : end]
    assert all(call[0] == "inspect_page" for call in store.method_calls)
    monkeypatch.setattr("sophia.cognition.reliability_report.MAX_REVIEWS", 2)
    store.inspect_page.side_effect = None
    assert (
        client.get(
            PATH, headers=AUTH, params={"life_id": life.memory.life_id}
        ).status_code
        == 422
    )


def test_forecast_errors_do_not_disclose_journal(inspector):
    client, store = inspector
    store.inspect_page.return_value = None
    assert client.get(PATH, headers=AUTH).status_code == 404
    assert store.inspect_page.call_args.args == ("test-life",)
    store.inspect_page.side_effect = CorruptExperienceStore("private-record")
    failed = client.get(PATH, headers=AUTH)
    assert failed.status_code == 503 and "private-record" not in failed.text
