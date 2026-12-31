"""Ordinary admission of sensor-only measurements with no command interface."""

import hashlib

import pytest

from sophia.cognition.body_observations import BodyObservationSession, observation_cue
from sophia.cognition.continuing_memory import ContinuingMemory
from sophia.cognition.experience import ExperienceEncoder
from tests.unit.cognition.test_continuing_memory import JournalDouble, coordinator

pytestmark = pytest.mark.unit


class Stationary:
    def __init__(self, name="bench", session="a"):
        self.manifest = {
            "body_id": name,
            "entity_id": session,
            "actuators": [],
            "clock": "realtime",
            "time_basis": "sim_seconds",
            "world_frame": "rig",
            "sensors": [
                {"name": "rgb", "dtype": "uint8", "frame": "lens", "shape": [1, 1, 3]},
                {"name": "imu", "dtype": "float32", "shape": [2], "units": "g"},
                {"name": "lidar", "dtype": "float32", "shape": [5]},
            ],
            "unavailable_capabilities": ["lidar"],
        }
        self.reply = {
            "capture_time": 2,
            "body_time": 2.2,
            "observation": {"rgb": [[[7, 0, 42]]], "imu": [0.0, 0.0]},
            "sensor_times": {"imu": 1.9},
            "sensor_status": {"imu": "quiet"},
        }

    def describe(self):
        return self.manifest

    def observe(self):
        return self.reply


@pytest.fixture
def memory():
    store = JournalDouble("body:bench")
    owner = ContinuingMemory(store, store.life_id)
    try:
        yield coordinator(owner)
    finally:
        owner.close()


def test_stationary_readback_and_per_modality_reconstruction_after_reload():
    body = Stationary()
    store = JournalDouble("body:bench")
    owner = ContinuingMemory(store, store.life_id)
    try:
        memory = coordinator(owner)
        receipt = BodyObservationSession(memory, body).observe()
        decoded = memory.readback(receipt)
        event = decoded.experience
        assert event.content["body_id"] == "bench"
        assert event.conversation_id == "a"
        assert event.content["time_basis"] == "sim_seconds"
        samples = event.content["samples"]
        assert samples["rgb"]["frame"] == "lens"
        assert samples["rgb"]["value"] == [[[7, 0, 42]]]
        assert samples["imu"]["status"] == "quiet"
        assert samples["imu"]["capture_time"] == 1.9
        assert samples["imu"]["value"] == [0, 0]
        assert samples["lidar"]["status"] == "unavailable"
        assert "value" not in samples["lidar"]
    finally:
        owner.close()
    restored = ContinuingMemory(store, store.life_id)
    try:
        memory = coordinator(restored)
        for sensor in (None, "rgb", "imu"):
            assert [r.experience for r in memory.recall(observation_cue(sensor))] == [
                event
            ]
        assert not memory.recall(observation_cue("lidar"))
        assert not memory.recall(observation_cue("unseen"))
        assert (
            memory.recall(observation_cue("imu", value=[0.0, 0.0]))[0].experience
            == event
        )
        assert not memory.recall(observation_cue("imu", value=[0.0, 1.0]))
    finally:
        restored.close()


def test_sensor_errors_are_not_fresh_measurements(memory):
    body = Stationary()
    session = BodyObservationSession(memory, body, max_age={"imu": 0.1})
    body.reply["observation"]["rgb"] = [[[0, 0, 256]]]
    samples = memory.readback(session.observe()).experience.content["samples"]
    assert samples["rgb"]["status"] == "invalid"
    assert samples["imu"]["status"] == "stale"
    assert all("value" not in s for s in samples.values())
    with pytest.raises(ValueError, match="stale"):
        session.observe()
    body.reply.update(
        capture_time=3,
        body_time=3,
        observation={"imu": [float("nan"), 1]},
        sensor_times={},
        sensor_status={},
    )
    samples = memory.readback(session.observe()).experience.content["samples"]
    assert samples["rgb"]["status"] == "missing"
    assert samples["imu"]["status"] == "invalid"
    assert not memory.recall(observation_cue("imu"))


def test_changed_source_or_session_rejected_before_admission(memory):
    body = Stationary()
    session = BodyObservationSession(memory, body)
    body.reply["body_id"] = "other"
    with pytest.raises(ValueError):
        session.observe()
    body.reply.pop("body_id")
    body.manifest["entity_id"] = "new"
    with pytest.raises(ValueError):
        session.observe()
    assert not memory.recall(observation_cue())


def test_identifiers_do_not_enter_material_or_lookup_cues(memory):
    first = memory.readback(BodyObservationSession(memory, Stationary()).observe())
    event = first.experience
    second = event.model_copy(
        update={
            "conversation_id": "z",
            "life_id": "body:elsewhere",
            "content_json": event.content_json.replace("bench", "elsewhere"),
        }
    )
    assert (
        ExperienceEncoder().encode(event, first.cues).material
        == ExperienceEncoder().encode(second, first.cues).material
    )


def test_referenced_binary_integrity_and_reconstruction(memory):
    original = bytes([7, 0, 42])
    body = Stationary()
    body.reply["observation"]["rgb"] = {
        "payload_ref": "opaque-key",
        "size_bytes": 3,
        "sha256": hashlib.sha256(original).hexdigest(),
    }
    data = {"opaque-key": original}
    session = BodyObservationSession(memory, body, read_payload=data.__getitem__)
    sample = memory.readback(session.observe()).experience.content["samples"]["rgb"]
    assert session.payload(sample) == original
    data["opaque-key"] = b"bad"
    with pytest.raises(ValueError, match="payload"):
        session.payload(sample)
    body.reply.update(capture_time=4, body_time=4)
    damaged = memory.readback(session.observe()).experience.content["samples"]["rgb"]
    assert damaged["status"] == "invalid" and "value" not in damaged
    del data["opaque-key"]
    body.reply.update(capture_time=5, body_time=5)
    assert (
        memory.readback(session.observe()).experience.content["samples"]["rgb"][
            "status"
        ]
        == "unavailable"
    )
