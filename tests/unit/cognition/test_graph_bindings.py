"""Verify the archived opaque encoding and immutable graph-binding references."""

import hashlib
import math

import pytest
import torch
from pydantic import ValidationError

from sophia.cognition.graph_bindings import (
    GRAPH_BINDING_REPRESENTATION,
    GraphBinding,
    GraphBindingRef,
    _binding_id,
    _identity_phasor,
    _meaning_digest,
)
from sophia.cognition.experience import WIDTH
from sophia.cognition.tensors import byte_equal, content_digest

pytestmark = pytest.mark.unit


def test_opaque_graph_cue_reuses_archived_generator():
    meaning = _meaning_digest("Paris", "entity")
    identity = f"{meaning}:test-node"
    seed = int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8], "big")
    phase = torch.rand(
        WIDTH, generator=torch.Generator().manual_seed(seed), dtype=torch.float32
    ) * (2 * math.pi)
    expected = torch.polar(torch.ones_like(phase), phase)
    observed = _identity_phasor("test-node", meaning)
    assert observed.shape == (WIDTH,) and observed.dtype == torch.complex64
    assert byte_equal(observed, expected)
    assert byte_equal(observed, _identity_phasor("test-node", meaning))
    assert not byte_equal(observed, _identity_phasor("other-node", meaning))
    assert not byte_equal(
        observed, _identity_phasor("test-node", _meaning_digest("Paris", "concept"))
    )
    assert _binding_id(
        "life-a", "test-node", meaning, GRAPH_BINDING_REPRESENTATION
    ) != _binding_id("life-b", "test-node", meaning, GRAPH_BINDING_REPRESENTATION)


def test_graph_binding_reference_round_trip_and_shape_validation():
    meaning = _meaning_digest("Paris", "entity")
    cue = _identity_phasor("test-node", meaning)
    reference = GraphBindingRef(
        binding_id="reference",
        node_uuid="test-node",
        name="Paris",
        node_type="entity",
        meaning_digest=meaning,
        representation=GRAPH_BINDING_REPRESENTATION,
        vector_digest=content_digest(cue),
        established_event_id="event-a",
    )
    assert GraphBindingRef.model_validate_json(reference.model_dump_json()) == reference
    with pytest.raises(ValidationError):
        reference.name = "alias"
    assert GraphBinding(reference, cue).reference == reference
    with pytest.raises(ValueError, match="complex64"):
        GraphBinding(reference, cue[None])
