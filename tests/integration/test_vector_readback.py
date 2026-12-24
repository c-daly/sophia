"""Read actual retained vectors through verified receipts, including restart."""

from datetime import UTC, datetime

import pytest
import torch

from sophia.cognition.continuing_memory import ContinuingMemory
from sophia.cognition.experience import (
    Experience,
    ExperienceDecoder,
    ExperienceEncoder,
    ExperienceKind,
    WIDTH,
    canonical_json,
)
from sophia.cognition.experience_service import ExperienceCoordinator
from sophia.cognition.experience_store import Neo4jExperienceStore
from sophia.cognition.inspection import CognitiveInspector, VectorSelectionError
from sophia.cognition.tensors import content_digest
from tests.integration.test_experience_store import isolated_life  # noqa: F401

pytestmark = pytest.mark.integration


def test_exact_vector_and_decoded_representation_survive_restart(
    isolated_life,  # noqa: F811
):
    driver, life = isolated_life
    store = Neo4jExperienceStore(driver)
    memory = ContinuingMemory(store, life, checkpoint_interval=1)
    coordinator = ExperienceCoordinator(
        memory, ExperienceEncoder(), ExperienceDecoder()
    )
    inspector = CognitiveInspector(store, coordinator)
    angle = torch.arange(WIDTH, dtype=torch.float32) / WIDTH
    cue = torch.complex(torch.cos(angle), torch.sin(angle)).unsqueeze(0)
    event = Experience(
        life_id=life,
        event_id="vector-test",
        conversation_id="conversation",
        request_id="request",
        kind=ExperienceKind.OBSERVATION,
        source="test",
        role="user",
        occurred_at=datetime.now(UTC),
        content_json=canonical_json({"meaning": "retained alongside its vector"}),
    )
    retained = {}
    try:
        receipt = coordinator.admit(event, cue)
        for kind in (
            "outer_whole",
            "material_whole",
            "material_member",
            "cue_member",
            "time",
        ):
            result = inspector.read_vector(life, event.event_id, kind, 0)
            assert result is not None and result.source == "verified_retained"
            assert result.vector is not None
            vector = result.vector
            assert vector.width == WIDTH and len(vector.real) == WIDTH
            assert vector.imaginary is not None and len(vector.imaginary) == WIDTH
            reconstructed = torch.complex(
                torch.tensor(vector.real, dtype=torch.float32),
                torch.tensor(vector.imaginary, dtype=torch.float32),
            )
            assert content_digest(reconstructed) == vector.digest
            retained[kind] = result
        assert retained["outer_whole"].vector.digest == receipt.whole_digest
        assert retained["material_whole"].vector.digest == receipt.material_digest
        assert retained["time"].vector.digest == receipt.time_digest
        decoded = inspector.readback(life, event.event_id)
        assert decoded is not None and decoded.content == event.content
        assert memory.sequence == 1
        with pytest.raises(VectorSelectionError):
            inspector.read_vector(life, event.event_id, "cue_member", 1)
        unavailable = CognitiveInspector(store, None).read_vector(
            life, event.event_id, "outer_whole", 0
        )
        assert unavailable is not None and unavailable.source == "unavailable"
        assert unavailable.vector is None
    finally:
        memory.close()

    reopened = ContinuingMemory(
        Neo4jExperienceStore(driver), life, checkpoint_interval=1
    )
    try:
        inspector = CognitiveInspector(
            store,
            ExperienceCoordinator(reopened, ExperienceEncoder(), ExperienceDecoder()),
        )
        for kind, expected in retained.items():
            assert inspector.read_vector(life, event.event_id, kind, 0) == expected
        assert reopened.sequence == 1
    finally:
        reopened.close()
