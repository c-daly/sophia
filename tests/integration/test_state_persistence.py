"""State replacement regressions against the ordinary API and Neo4j."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import monotonic, sleep
from uuid import uuid4

import pytest

pytestmark = pytest.mark.integration


def readback(client, edge_id):
    """Read exact storage identities and properties independently of the API."""
    with client.driver.session(database=client.database) as session:
        state = session.run(
            "MATCH (n:Node {uuid:'current_state'}) "
            "RETURN elementId(n) AS id, properties(n) AS properties"
        ).data()
        edge = session.run(
            "MATCH (e:Node {uuid:$id})-[f:FROM]->(s), (e)-[t:TO]->(d) "
            "RETURN elementId(e) AS id, properties(e) AS properties, "
            "elementId(s) AS source, elementId(d) AS target, "
            "elementId(f) AS from_id, elementId(t) AS to_id",
            id=edge_id,
        ).data()
    return {"state": state, "edge": edge}


def test_rejected_state_preserves_node_and_edges(
    http_client, auth_headers, hcg_client, monkeypatch, record_property
):
    accepted = {
        "red_block": {"location": "table", "grasped": True},
        "retire_after_update": {"value": 17},
    }
    response = http_client.post(
        "/state", headers=auth_headers, json={"state": accepted}
    )
    assert response.status_code == 200, response.text
    target = str(uuid4())
    hcg_client.add_node(uuid=target, name="Rollback target", node_type="object")
    edge_id = hcg_client.add_edge("current_state", target, "LOCATED_AT")
    try:
        before_api = http_client.get("/state", headers=auth_headers).json()
        for key, value in accepted.items():
            assert before_api["state"][key] == value
        before = readback(hcg_client, edge_id)
        assert len(before["state"]) == len(before["edge"]) == 1

        invalid = dict(accepted, nodeType="conflicting_state_type")
        response = http_client.post(
            "/state", headers=auth_headers, json={"state": invalid}
        )
        assert response.status_code == 422, response.text
        assert "Node validation failed" in response.json()["detail"]
        after_validation = readback(hcg_client, edge_id)
        after_api = http_client.get("/state", headers=auth_headers).json()
        assert after_validation == before
        assert after_api["state"] == before_api["state"]
        assert after_api["state_id"] == before_api["state_id"]

        # Simulate a later write failure after state/edge cleanup in the actual
        # transaction. Neo4j must restore the original graph, not a new copy.
        def fail_write(*args, **kwargs):
            raise RuntimeError("injected replacement write failure")

        with monkeypatch.context() as patch:
            patch.setattr(hcg_client, "add_node", fail_write)
            with pytest.raises(
                RuntimeError, match="injected replacement write failure"
            ):
                hcg_client.update_current_state(
                    lambda _: {"replacement": True}, source="test"
                )
        after_failure = readback(hcg_client, edge_id)
        assert after_failure == before

        # The execution link is part of the same state commit. A failed link
        # rolls back the replacement even after add_node has succeeded.
        with monkeypatch.context() as patch:
            patch.setattr(hcg_client, "add_edge", fail_write)
            with pytest.raises(
                RuntimeError, match="injected replacement write failure"
            ):
                hcg_client.update_current_state(
                    lambda _: {"replacement": True},
                    source="executor",
                    execution_id=target,
                )
        after_link_failure = readback(hcg_client, edge_id)
        assert after_link_failure == before

        # add_edge's legacy return value alone cannot detect missing endpoints.
        # An absent execution record must also roll back the state replacement.
        with pytest.raises(
            RuntimeError, match="Execution state attachment was not written"
        ):
            hcg_client.update_current_state(
                lambda _: {"replacement": True},
                source="executor",
                execution_id=str(uuid4()),
            )
        after_missing_execution = readback(hcg_client, edge_id)
        assert after_missing_execution == before

        replacement = {"red_block": {"location": "bin", "grasped": False}}
        valid = http_client.post(
            "/state", headers=auth_headers, json={"state": replacement}
        )
        assert valid.status_code == 200, valid.text
        updated_api = http_client.get("/state", headers=auth_headers).json()
        assert updated_api["state"]["red_block"] == replacement["red_block"]
        assert "retire_after_update" not in updated_api["state"]
        updated = readback(hcg_client, edge_id)
        assert len(updated["state"]) == 1
        assert updated["state"][0]["id"] == before["state"][0]["id"]
        assert updated["edge"] == []
        record_property(
            "graph_readbacks",
            json.dumps(
                {
                    "before": before,
                    "public_rejection": response.json(),
                    "after_validation": after_validation,
                    "after_failure": after_failure,
                    "after_link_failure": after_link_failure,
                    "after_missing_execution": after_missing_execution,
                    "after_replacement": updated,
                    "accepted_api": before_api,
                    "rejected_api": after_api,
                    "replaced_api": updated_api,
                }
            ),
        )
    finally:
        hcg_client.delete_node(target)


def test_absent_state_does_not_leave_partial_graph_identity(
    http_client, auth_headers, hcg_client, record_property
):
    # An initial rejected creation and an execution with nothing to change
    # must leave the world state absent, including any temporary lock node.
    hcg_client.delete_node("current_state")
    before = readback(hcg_client, "unused")
    assert before["state"] == []
    rejected = http_client.post(
        "/state",
        headers=auth_headers,
        json={"state": {"nodeType": "conflicting_state_type"}},
    )
    assert rejected.status_code == 422, rejected.text
    after_rejection = readback(hcg_client, "unused")
    assert after_rejection == before
    assert hcg_client.update_current_state(lambda _: None, source="executor") == (
        {},
        None,
    )
    after_noop = readback(hcg_client, "unused")
    assert after_noop == before
    created = http_client.post(
        "/state", headers=auth_headers, json={"state": {"counter": 3}}
    )
    assert created.status_code == 200, created.text
    accepted = readback(hcg_client, "unused")
    assert len(accepted["state"]) == 1
    assert accepted["state"][0]["properties"]["counter"] == 3
    malformed = http_client.post("/state", headers=auth_headers, json={"state": []})
    assert malformed.status_code == 422, malformed.text
    assert readback(hcg_client, "unused") == accepted
    record_property(
        "creation_readbacks",
        json.dumps(
            {
                "before": before,
                "rejected": rejected.json(),
                "after_rejection": after_rejection,
                "after_noop": after_noop,
                "accepted": accepted,
                "malformed": malformed.json(),
            }
        ),
    )


def test_state_transforms_serialize_on_latest_accepted_state(
    http_client, auth_headers, hcg_client, record_property
):
    response = http_client.post(
        "/state", headers=auth_headers, json={"state": {"counter": 0}}
    )
    assert response.status_code == 200, response.text
    first_entered = Event()
    second_started = Event()
    second_entered = Event()
    release_first = Event()

    def first(previous):
        first_entered.set()
        assert release_first.wait(10)
        return {"counter": previous["counter"] + 1}

    def second(previous):
        second_entered.set()
        return {"counter": previous["counter"] + 1}

    def second_writer():
        second_started.set()
        return hcg_client.update_current_state(second, source="test")

    with ThreadPoolExecutor(max_workers=2) as pool:
        one = pool.submit(hcg_client.update_current_state, first, source="test")
        try:
            assert first_entered.wait(10)
            two = pool.submit(second_writer)
            assert second_started.wait(10)
            # Observe the second writer waiting inside Neo4j, independently of
            # Python thread scheduling or the transform's callback timing.
            blocked = []
            deadline = monotonic() + 5
            with hcg_client.driver.session(database=hcg_client.database) as session:
                while monotonic() < deadline and not blocked:
                    blocked = session.run(
                        "SHOW TRANSACTIONS YIELD currentQuery, status "
                        "WHERE currentQuery CONTAINS 'MERGE (n:Node {uuid: $uuid})' "
                        "AND status STARTS WITH 'Blocked' "
                        "RETURN currentQuery, status"
                    ).data()
                    if not blocked:
                        sleep(0.05)
            assert blocked
            assert not second_entered.is_set()
        finally:
            release_first.set()
        before_one, after_one = one.result(timeout=15)
        before_two, after_two = two.result(timeout=15)
    assert (before_one["counter"], after_one["counter"]) == (0, 1)
    assert (before_two["counter"], after_two["counter"]) == (1, 2)
    final = http_client.get("/state", headers=auth_headers).json()
    assert final["state"]["counter"] == 2
    record_property(
        "serialized_state_transforms",
        json.dumps(
            {
                "blocked": blocked,
                "first": [before_one, after_one],
                "second": [before_two, after_two],
                "final": final,
            }
        ),
    )


def test_execute_persists_result_and_state_link(
    http_client, auth_headers, hcg_client, record_property
):
    response = http_client.post(
        "/state",
        headers=auth_headers,
        json={"state": {"red_block": {"location": "table", "grasped": True}}},
    )
    assert response.status_code == 200, response.text
    goal = {"description": "move red_block to bin", "target_state": "red_block_in_bin"}
    plan = http_client.post("/plan", headers=auth_headers, json={"goal": goal})
    assert plan.status_code == 201, plan.text
    assert plan.json()["plan"]
    execution = http_client.post(
        "/execute",
        headers=auth_headers,
        json={"plan_id": plan.json()["plan_id"], "dry_run": False},
    )
    assert execution.status_code == 201, execution.text
    result = execution.json()
    assert result["overall_status"] == "success"
    expected = {"location": "bin", "grasped": False}
    assert result["results"][-1]["state_changes"]["red_block"] == expected
    final = http_client.get("/state", headers=auth_headers).json()
    assert final["state"]["red_block"] == expected
    execution_id = result["execution_id"]
    graph = readback(hcg_client, f"e_{execution_id}_results_in_state")
    assert len(graph["edge"]) == 1
    assert graph["edge"][0]["properties"]["source"] == execution_id
    assert graph["edge"][0]["properties"]["relation"] == "RESULTS_IN"
    assert graph["edge"][0]["target"] == graph["state"][0]["id"]
    record_property(
        "execution_readback",
        json.dumps({"execution": result, "state": final, "graph": graph}),
    )
