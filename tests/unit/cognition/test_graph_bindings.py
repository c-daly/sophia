"""Verify content cues and immutable graph-binding references."""

import pytest
import torch
from pydantic import ValidationError

from sophia.cognition.graph_bindings import (
    GRAPH_BINDING_REPRESENTATION,
    GraphBinding,
    GraphBindingRef,
    _binding_id,
    _meaning_cue,
    _meaning_digest,
    _node_meaning,
)
from sophia.cognition.experience import WIDTH
from sophia.cognition.tensors import byte_equal, content_digest

pytestmark = pytest.mark.unit


def test_graph_cue_uses_name_and_type_while_storage_keys_distinguish_nodes():
    meaning = _meaning_digest("Paris", "entity")
    observed = _meaning_cue("Paris", "entity")
    assert observed.shape == (WIDTH,) and observed.dtype == torch.complex64
    assert byte_equal(observed, _meaning_cue("Paris", "entity"))
    assert not byte_equal(observed, _meaning_cue("Lyon", "entity"))
    assert not byte_equal(observed, _meaning_cue("Paris", "concept"))
    assert _binding_id(
        "life-a", "test-node", meaning, GRAPH_BINDING_REPRESENTATION
    ) != _binding_id("life-a", "other-node", meaning, GRAPH_BINDING_REPRESENTATION)
    assert _binding_id(
        "life-a", "test-node", meaning, GRAPH_BINDING_REPRESENTATION
    ) != _binding_id("life-b", "test-node", meaning, GRAPH_BINDING_REPRESENTATION)


def test_graph_uses_resolved_content_across_node_ids_and_rejects_id_as_label():
    def cue(node_uuid):
        node = {"uuid": node_uuid, "type": "entity", "name": "Paris"}
        meaning = _node_meaning(node, node_uuid)
        assert meaning is not None
        assert _node_meaning({**node, "name": node_uuid}, node_uuid) is None
        return _meaning_cue(*meaning)

    assert byte_equal(cue("node-one"), cue("node-two"))


def test_graph_binding_reference_round_trip_and_shape_validation():
    meaning = _meaning_digest("Paris", "entity")
    cue = _meaning_cue("Paris", "entity")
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
