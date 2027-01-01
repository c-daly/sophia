"""Ask about an admitted proposal before attaching its mentions to graph nodes."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from sophia.cognition.associative_enrichment import GraphAnnotation
from sophia.cognition.experience import WIDTH, AdmissionReceipt, ExperienceKind
from sophia.cognition.experience_content import text_cues
from sophia.cognition.experience_service import ExperienceCoordinator
from sophia.cognition.graph_bindings import (
    GRAPH_BINDING_PROPERTY,
    GRAPH_BINDING_REPRESENTATION,
    resolved_cue,
)
from sophia.cognition.tensors import content_digest
from sophia.ingestion.association_delivery import graph_bound_annotation_event_id

# One bounded question across the proposal. Missing evidence cannot authorize a match.
MAX_QUESTION_ROWS = 32
MAX_READBACKS = 8


@dataclass(frozen=True)
class ProposalRecognition:
    """Sophia coordinates two independent readers. Only encoded content enters AM."""

    experiences: ExperienceCoordinator
    receipt: AdmissionReceipt
    conversation_id: str
    request_id: str

    def __call__(self, names: list[str], candidates: list[list[dict]]) -> dict:
        # Ask with both the uncommitted mentions and the meanings of the live
        # candidates. Keep IDs out of the question, including on alias collisions.
        vectors: dict[str, torch.Tensor] = {}
        meanings: dict[str, tuple[str, str, str]] = {}
        bindings: dict[str, dict] = {}
        truncated = False
        for group in candidates:
            for node in group:
                if node["uuid"] in meanings:
                    continue
                # Reserve room for literal proposal content even in a crowded graph.
                if len(vectors) >= MAX_QUESTION_ROWS - 1:
                    truncated = True
                    break
                meaning = resolved_cue(node, node["uuid"])
                if meaning is None:
                    continue
                cue = meaning[2]
                digest = content_digest(cue)
                meanings[node["uuid"]] = (meaning[0], meaning[1], digest)
                refs = (node.get("properties") or {}).get(GRAPH_BINDING_PROPERTY)
                if isinstance(refs, dict) and isinstance(
                    ref := refs.get(self.receipt.life_id), dict
                ):
                    bindings[node["uuid"]] = ref
                vectors[digest] = cue
        for name in dict.fromkeys(names):
            if len(vectors) >= MAX_QUESTION_ROWS:
                break
            if name:
                for cue in text_cues(name, WIDTH):
                    vectors[content_digest(cue)] = cue
                    if len(vectors) >= MAX_QUESTION_ROWS:
                        break
        if not vectors:
            return {"status": "no_cue"}
        prior = self.experiences.associate(
            self.receipt,
            conversation_id=self.conversation_id,
            cues=torch.stack(list(vectors.values())),
        )
        # Evidence describes a previous encounter. Neither the current speech
        # nor a previous graph decision on the same request can corroborate it.
        encounters = []
        observations = []
        for earlier in prior[:MAX_READBACKS]:
            if (
                earlier.sequence >= self.receipt.sequence
                or earlier.occurred_at > self.receipt.occurred_at
            ):
                continue
            recalled = self.experiences.readback(earlier)
            event = recalled.experience
            if (
                event.request_id == self.request_id
                or event.conversation_id != self.conversation_id
                or event.life_id != self.receipt.life_id
            ):
                continue
            if (
                event.kind == ExperienceKind.OBSERVATION
                and event.role == "user"
                and event.source == "hermes"
            ):
                observations.append(event.event_id)
            if (
                event.kind != ExperienceKind.PROCESSING_RESULT
                or event.source != "sophia"
                or event.role != "graph_bound_annotation"
            ):
                continue
            annotation = GraphAnnotation.model_validate(event.content)
            metadata = annotation.proposal.get("metadata")
            origin = (
                metadata.get("experience_delivery")
                if isinstance(metadata, dict)
                else None
            )
            if (
                not annotation.bindings_complete
                or graph_bound_annotation_event_id(annotation.proposal_event_id)
                != event.event_id
                or annotation.proposal.get("source_service") != "hermes"
                or annotation.proposal.get("proposal_id")
                != annotation.proposal_event_id
                or not isinstance(origin, dict)
                or origin.get("role") != "user"
                or origin.get("event_id") != annotation.proposal_event_id
                or origin.get("request_id") != event.request_id
                or origin.get("conversation_id") != event.conversation_id
                or annotation.proposal_event_id not in event.related_event_ids
                or len(recalled.cues) != len(annotation.bindings)
            ):
                continue
            matched = [
                ref.node_uuid
                for ref, cue in zip(annotation.bindings, recalled.cues, strict=True)
                if ref.representation == GRAPH_BINDING_REPRESENTATION
                and meanings.get(ref.node_uuid)
                == (ref.name, ref.node_type, ref.vector_digest)
                and bindings.get(ref.node_uuid) == ref.model_dump(mode="json")
                and ref.vector_digest in vectors
                and ref.vector_digest == content_digest(cue)
            ]
            if len(matched) >= 2:
                encounters.append({"event_id": event.event_id, "nodes": matched})
        return {
            "status": "matched" if encounters or observations else "miss",
            "before_sequence": self.receipt.sequence,
            "truncated": truncated or len(prior) > MAX_READBACKS,
            "observations": observations,
            "encounters": encounters,
        }
