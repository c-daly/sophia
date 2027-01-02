"""Processes Hermes proposals -- Sophia's cognitive intake pathway.

Sophia receives structured proposals from Hermes (entities, embeddings,
text metadata) and decides what to ingest into the graph. She also searches
for relevant existing context to return.

Embeddings retrieve candidates. Sophia checks their correspondence and
prior encounters before attaching any proposed edges.
"""

import logging
import math
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from threading import RLock
from typing import Any, Literal, Tuple, cast
from uuid import uuid4

from neo4j import ManagedTransaction

from sophia.hcg_client.confidence import FIELDS, probability
from sophia.hcg_client.relationships import Relationship
from sophia.hcg_client.report_store import ReportStore

from sophia.hcg_client.embeddings import CONTENT_COLLECTION
from sophia.ingestion.proposal_processing_store import (
    ProcessingState,
    ProposalProcessingError,
    ProposalProcessingStore,
)
from sophia.ingestion.relationship_reports import (
    report_origin,
    reported_claim,
    resolve,
    resolved_names,
)
from sophia.maintenance import placement
from sophia.maintenance.type_snapshot import (
    publish_relation_snapshot,
    publish_type_snapshot,
)

logger = logging.getLogger(__name__)


class EmbeddingPersistenceError(RuntimeError):
    """Raised when flushing pending embeddings to Milvus fails.

    Retrieval and type discovery both depend on the content index. Surface
    failed writes so the caller can retry a partially ingested batch.
    """

    def __init__(
        self,
        message: str,
        *,
        failures: "dict[str, str] | None" = None,
    ) -> None:
        super().__init__(message)
        # Map of collection_type -> stringified underlying error.
        self.failures: dict[str, str] = failures or {}


try:
    from logos_observability import get_tracer

    tracer = get_tracer("sophia.proposal_processor")
except ImportError:
    from contextlib import nullcontext

    class _NoopTracer:
        def start_as_current_span(self, name: str, **kw: Any) -> nullcontext:  # type: ignore[type-arg]
            return nullcontext()

    tracer: Any = _NoopTracer()  # type: ignore[no-redef]

ENTITY_MATCH_THRESHOLD = 0.5
ENTITY_CANDIDATES = 5
RecognitionReader = Callable[[list[str], list[list[dict]]], dict]


def _choose(
    name: str, candidates: list[dict], anchors: set[str], memory: dict[str, Any]
) -> tuple[dict | None, str, list[str]]:
    """Apply the same exact correspondence required by graph binding.

    A name alone never retrieves an entity. A close embedding cannot turn a
    different mention into a binding for a node with another name.
    """
    compatible = {n["uuid"]: n for n in candidates if n["name"].strip() == name}
    if not compatible:
        return None, "possible_alias" if candidates else "new", []
    if len(compatible) == 1:
        return next(iter(compatible.values())), "compatible", []
    # A second unambiguous item in this proposal has to occur alongside
    # exactly one alternative. Never choose by index order or break a tie.
    supported: dict[str, list[str]] = {}
    for encounter in memory.get("encounters", ()):
        nodes = set(encounter["nodes"])
        if nodes.intersection(anchors - compatible.keys()):
            for uid in nodes.intersection(compatible):
                supported.setdefault(uid, []).append(encounter["event_id"])
    if len(supported) == 1 and not memory.get("truncated"):
        uid, evidence = next(iter(supported.items()))
        return compatible[uid], "remembered_together", evidence
    return None, "ambiguous", []


# Node/collection type literal shared with logos_hcg.
NodeType = Literal["Entity", "Concept", "State", "Process", "Edge"]

# All Milvus collections used by proposal processing.
ALL_MILVUS_COLLECTIONS: Tuple[NodeType, ...] = (
    "Entity",
    "Concept",
    "State",
    "Process",
    "Edge",
)

# Milvus collection types to search for context.
SEARCHABLE_COLLECTIONS = ("Entity", "Concept", "State", "Process")

# A node's realm (entity, concept or process) selects its initial parent.
# IS_A records membership. Every realm shares the same content index (#505).
#
# Realm triage collapses the hermes NER ontology type (`ONTOLOGY_TYPES`) to one of
# the 3 realms, LLM-free (the NER already ran). It is a tunable heuristic over the
# existing NER output, not a hard truth.
_ONTOLOGY_TYPE_TO_REALM = {
    # entity realm
    "entity": "entity",
    "location": "entity",
    "object": "entity",
    "agent": "entity",
    "workspace": "entity",
    "zone": "entity",
    # process realm
    "process": "process",
    "action": "process",
    # concept realm
    "concept": "concept",
    "state": "concept",
    "data": "concept",
    "goal": "concept",
    "plan": "concept",
    "capability": "concept",
}

# Keys that must not be overwritten by untrusted proposal properties.
_BINDING_PROPERTIES = frozenset({"cliste_bindings", "__sophia_binding_lock"})

_RESERVED_EDGE_KEYS = (
    frozenset(
        {
            "uuid",
            "source",
            "target",
            "relation",
            "type",
            "bidirectional",
            "created_at",
            "updated_at",
            "confidence_source_for",
            "extraction_confidence",
            "placed_by",
            "derivation",
            "source_service",
            "raw_text",
        }
    )
    | _BINDING_PROPERTIES
    | FIELDS
)

# #217: specific typing (instance -> type IS_A) is NOT created at ingest. The
# realm-park already writes the one upward IS_A (node -> realm root); emergence/
# drainage later reparents it onto a minted type. An LLM-proposed IS_A edge here
# would mint a positional type at ingest (bypassing emergence) and leave the node
# with two upward IS_A edges. Such edges are dropped; non-IS_A relations are kept.
_DEFERRED_TYPING_RELATION = "IS_A"
_PRIVATE_CONTEXT_FIELDS = (FIELDS - {"confidence"}) | {
    "reply_state",
    "confidence_source_for",
    "extraction_confidence",
}


def _realm_for(ontology_type: object) -> str:
    """Collapse a hermes NER ontology type to one of the 3 realms.

    LLM-free triage over the existing NER output (#505, DESIGN s5). An unknown,
    missing, or non-string ontology type (a malformed payload) defaults to the
    ``entity`` realm rather than raising.
    """
    return _ONTOLOGY_TYPE_TO_REALM.get(
        str(ontology_type or "").strip().lower(), "entity"
    )


def _collection_for(node_type: str) -> str:
    """Return the single Milvus content collection for any content node type.

    Content embeds into one collection keyed by uuid; ``node_type`` (the realm) is
    not a collection selector (#505).
    """
    return CONTENT_COLLECTION


def _squared_l2_distance(a: list[float], b: list[float]) -> float:
    """Squared Euclidean (L2) distance between two vectors.

    Matches Milvus' L2 metric (which returns squared distance), so distances
    computed here are directly comparable to ``ENTITY_MATCH_THRESHOLD`` and to
    ``search_similar`` scores. Lower is more similar.
    """
    return sum((x - y) ** 2 for x, y in zip(a, b, strict=True))


class _ProcessingAttempt:
    """Read a retained decision or commit a newly established one before using it."""

    def __init__(
        self,
        store: ProposalProcessingStore,
        processing_id: str,
        state: ProcessingState,
        ownership_check: Callable[[], None] | None,
    ) -> None:
        self.store = store
        self.processing_id = processing_id
        self.steps = state.steps
        self.check = ownership_check

    def once(self, step: str, operation: Callable[[], dict]) -> dict:
        if step not in self.steps:
            if self.check is not None:
                self.check()
            value = operation()
            if self.check is not None:
                self.check()
            self.steps[step] = self.store.remember(self.processing_id, step, value)
        return self.steps[step]

    def graph_once(
        self, step: str, operation: Callable[[ManagedTransaction], dict]
    ) -> dict:
        if step not in self.steps:
            if self.check is not None:
                self.check()
            self.steps[step] = self.store.apply_graph_effect(
                self.processing_id, step, operation
            )
            if self.check is not None:
                self.check()
        return self.steps[step]

    def marker(self, step: str) -> dict[str, str]:
        return {
            "proposal_processing_life_id": self.store.life_id,
            "proposal_processing_id": self.processing_id,
            "proposal_processing_step": step,
        }

    def verifies(self, record: dict, step: str) -> bool:
        props = record.get("properties") or {}
        return all(props.get(key) == value for key, value in self.marker(step).items())


def _step(
    attempt: _ProcessingAttempt | None, step: str, operation: Callable[[], dict]
) -> dict:
    return attempt.once(step, operation) if attempt is not None else operation()


def _claim_provenance(proposal: dict) -> tuple[str, dict]:
    metadata = proposal.get("metadata") or {}
    delivery = metadata.get("experience_delivery") or {}
    role = delivery.get("role", metadata.get("extraction_source", metadata.get("role")))
    generated = isinstance(role, str) and role.lower() in {
        "assistant",
        "reply",
        "assistant_reply",
        "output",
    }
    provenance = {
        f"experience_{key}": delivery[key]
        for key in (
            "event_id",
            "kind",
            "role",
            "conversation_id",
            "request_id",
            "occurred_at",
            "produced_at",
            "related_event_ids",
            "generation",
        )
        if delivery.get(key) is not None
    }
    return ("imagined" if generated else "observed"), provenance


def _claim_properties(record: dict) -> dict:
    """Keep arbitrary material separate from Sophia's identity and evidence."""
    return {
        k: v
        for k, v in (record.get("properties") or {}).items()
        if k not in _RESERVED_EDGE_KEYS
        and k != "name"
        and not k.startswith(("proposal_processing_", "experience_", "__sophia_"))
    }


class ProposalProcessor:
    """Processes proposals from Hermes into graph knowledge."""

    def __init__(
        self,
        hcg_client: Any,
        milvus_sync: Any,
        event_bus: Any | None = None,
        redis_client: Any | None = None,
        processing_store: ProposalProcessingStore | None = None,
        ownership_check: Callable[[], None] | None = None,
        require_notification: bool = False,
    ) -> None:
        self._hcg = hcg_client
        self._milvus = milvus_sync
        self._event_bus = event_bus
        self._redis = redis_client
        self._processing_store = processing_store
        self._processing_lock = RLock()
        self._ownership_check = ownership_check
        self._require_notification = require_notification
        # Publish both catalogs even when the graph predates this worker.
        self._write_type_snapshot()
        publish_relation_snapshot(self._hcg, self._redis)

    def _publish_batch_event(
        self,
        stored_node_ids: list[str],
        stored_edge_ids: list[str],
        new_types: list[dict[str, str]],
        updated_types: list[dict[str, str]],
        affected_node_uuids: list[str],
        *,
        strict: bool = False,
    ) -> None:
        """Publish a batch event summarizing the proposal processing."""
        # Both direct ingestion and durable notification retries come here
        # after graph commit. Hermes reloads the keys on proposal_processed.
        if stored_node_ids or new_types or updated_types:
            publish_type_snapshot(
                self._hcg, self._redis, notify=self._event_bus is None
            )
        if stored_edge_ids:
            publish_relation_snapshot(
                self._hcg, self._redis, notify=self._event_bus is None
            )
        if self._event_bus is None:
            return
        try:
            self._event_bus.publish(
                "logos:sophia:proposal_processed",
                {
                    "event_type": "proposal_processed",
                    "source": "sophia",
                    "payload": {
                        "new_types": new_types,
                        "updated_types": updated_types,
                        "stored_node_ids": stored_node_ids,
                        "stored_edge_ids": stored_edge_ids,
                        "affected_node_uuids": affected_node_uuids,
                    },
                },
            )
        except Exception:
            if strict:
                raise
            logger.exception("Failed to publish proposal_processed event")

    def _notify_completed(
        self,
        store: ProposalProcessingStore,
        processing_id: str,
        result: dict,
        proposal: dict,
    ) -> None:
        nodes, edges = result["stored_node_ids"], result["stored_edge_ids"]
        affected = list(nodes)
        # Reused mentions need a discovery job only for a direct report.
        # A question, echo or arbitrary mention alone schedules no extra work.
        if report_origin(proposal, processing_id):
            names = resolved_names(result.get("resolved_mentions", []))
            for edge in proposal.get("proposed_edges") or []:
                if reported_claim(edge) is None or edge.get("bidirectional"):
                    continue
                claim = resolve(edge, names)
                if claim:
                    affected.extend((claim.source, claim.target))
            affected = list(dict.fromkeys(affected))
        if not affected and not edges:
            return
        if self._event_bus is None and not self._require_notification:
            if self._redis is not None:
                self._publish_batch_event(nodes, edges, [], [], affected)
            return

        def publish() -> None:
            if self._event_bus is None:
                raise ProposalProcessingError(
                    "proposal processing notification transport unavailable"
                )
            self._publish_batch_event(nodes, edges, [], [], affected, strict=True)

        # Check the durable notification receipt before requiring a live bus:
        # a completed, already-notified proposal is safe to retry during an outage.
        store.notify(processing_id, publish)

    def _write_type_snapshot(self) -> None:
        """Write full type list to Redis for Hermes initial sync.

        Delegates to the shared positional snapshot writer so ingest, the
        scheduler reconcile loop, and the emergence event all produce an
        identical snapshot of the real (incoming-IS_A) type layer.
        """
        publish_type_snapshot(self._hcg, self._redis)

    def process(
        self,
        proposal: dict,
        *,
        processing_id: str | None = None,
        recognition: RecognitionReader | None = None,
    ) -> dict:
        """Resolve and apply a proposal, replaying durable results for reliable deliveries."""
        if processing_id is None:
            return self._process(proposal, None, recognition)
        if self._processing_store is None:
            raise ProposalProcessingError(
                "reliable proposal processing requires a durable store"
            )
        # Both the worker and direct callers share this processor in the lifespan.
        # Serializing here also keeps sibling embedding matching consistent.
        with self._processing_lock:
            if self._ownership_check is not None:
                self._ownership_check()
            state = self._processing_store.begin(processing_id, proposal)
            if state.result is not None:
                self._notify_completed(
                    self._processing_store, processing_id, state.result, proposal
                )
                return state.result
            attempt = _ProcessingAttempt(
                self._processing_store, processing_id, state, self._ownership_check
            )
            return self._process(proposal, attempt, recognition)

    def _graph_step(
        self,
        attempt: _ProcessingAttempt | None,
        step: str,
        operation: Callable[[], dict],
    ) -> dict:
        if attempt is None:
            return operation()

        def run(transaction: ManagedTransaction) -> dict:
            # The journal owns the fenced transaction. Reuse it for normal HCG
            # validation, reads, mutations and their durable step receipt.
            with self._hcg.in_transaction(transaction):
                return operation()

        return attempt.graph_once(step, run)

    def _reply_state(self, proposal: dict) -> list[dict]:
        """Expose only state explicitly shared with this conversation.

        The current scene can include unrelated observations and control data.
        An absent projection supplies no information about Sophia's state.
        """
        metadata = proposal.get("metadata") or {}
        # ConversationDelivery validates the typed origin against its envelope.
        # Outer metadata is only authoritative for legacy proposals.
        if "experience_delivery" in metadata:
            origin = metadata["experience_delivery"]
            if not isinstance(origin, dict):
                return []
            conversation = origin.get("conversation_id")
            if metadata.get("conversation_id", conversation) != conversation:
                return []
        else:
            conversation = metadata.get("conversation_id")
        if (
            metadata.get("sophia_voice") is not True
            or not isinstance(conversation, str)
            or not conversation.strip()
        ):
            return []
        try:
            node = self._hcg.get_node("current_state")
        except Exception:
            logger.warning("Current reply state is unavailable")
            return []
        if not isinstance(node, dict) or node.get("type") != "state":
            return []
        properties = node.get("properties")
        if not isinstance(properties, dict):
            return []
        projection = properties.get("reply_state")
        if (
            not isinstance(projection, dict)
            or projection.get("conversation_id") != conversation
        ):
            return []
        content = projection.get("content")
        if not isinstance(content, dict) or not content:
            return []
        return [
            {
                "kind": "sophia_state",
                "as_of": datetime.now(timezone.utc).isoformat(),
                "content": content,
            }
        ]

    def _initial_context(self, proposal: dict, *, strict: bool) -> dict:
        # Capture the state in the same durable step as the retrieved context.
        # A retried proposal must not acquire a newer view of the world.
        state = self._reply_state(proposal)
        relevant_context: list[dict] = []
        names: dict[str, str | None] = {}
        doc_emb = proposal.get("document_embedding")
        if not doc_emb or not doc_emb.get("embedding"):
            return {
                "relevant_context": [],
                "reply_state": state,
                "names": names,
                "inspection": {"searched": False},
            }

        def search(collection: str) -> list[dict]:
            try:
                return cast(
                    list[dict],
                    self._milvus.search_similar(
                        node_type=collection,
                        query_embedding=doc_emb["embedding"],
                        top_k=5,
                    ),
                )
            except Exception:
                if strict:
                    raise
                logger.debug("Search in %s failed", collection, exc_info=True)
                return []

        # Capture the assembled context and endpoint name mapping as one decision.
        # Recomputing either after graph writes could expose the proposal itself.
        with tracer.start_as_current_span("proposal_processor.context_search"):
            all_matches = []
            with ThreadPoolExecutor(
                max_workers=len(SEARCHABLE_COLLECTIONS)
            ) as executor:
                futures = [
                    executor.submit(search, collection)
                    for collection in SEARCHABLE_COLLECTIONS
                ]
                for future in as_completed(futures):
                    all_matches.extend(future.result())
            match_uuids = [match["uuid"] for match in all_matches]
            nodes = (
                {node["uuid"]: node for node in self._hcg.get_nodes_batch(match_uuids)}
                if match_uuids
                else {}
            )
            for match in all_matches:
                node = nodes.get(match["uuid"])
                if node:
                    relevant_context.append(self._context_entry(node, match))
                    if node.get("name"):
                        # A shared label can describe several graph nodes. Keep
                        # the context, but never bind an edge by arrival order.
                        key = node["name"]
                        if names.setdefault(key, match["uuid"]) != match["uuid"]:
                            names[key] = None
            relevant_context.sort(key=lambda item: item.get("score", float("inf")))
        return {
            "relevant_context": relevant_context[:10],
            "reply_state": state,
            "names": names,
            "inspection": {
                "searched": True,
                "candidate_count": len(all_matches),
                "distinct_candidate_count": len(set(match_uuids)),
                "resolved_candidate_count": len(nodes),
                "returned_count": len(relevant_context[:10]),
            },
        }

    @staticmethod
    def _context_entry(node: dict, match: dict) -> dict:
        return {
            "node_uuid": match["uuid"],
            "name": node.get("name", ""),
            "type": node.get("type", ""),
            "properties": {
                key: value
                for key, value in (node.get("properties") or {}).items()
                if key not in _PRIVATE_CONTEXT_FIELDS
            },
            "score": match["score"],
        }

    def _realm_roots(self, *, strict: bool) -> dict:
        # Realm roots are resolved by name, never from a type catalog that omits
        # roots without children. A missing root is a real unparked decision.
        try:
            return {
                name: node["uuid"]
                for name, node in self._hcg.find_nodes_by_names(
                    ["entity", "concept", "process"]
                ).items()
            }
        except Exception:
            if strict:
                raise
            logger.exception(
                "ingest: failed to resolve realm roots; nodes will be created unparked"
            )
            return {}

    def _recognize(
        self, proposal: dict, recognition: RecognitionReader | None, *, strict: bool
    ) -> dict:
        nodes = proposal.get("proposed_nodes") or []
        names = [
            n["name"].strip() if isinstance(n.get("name"), str) else "" for n in nodes
        ]
        distances: list[dict[str, float]] = []
        for name, proposed in zip(names, nodes, strict=True):
            scores: dict[str, float] = {}
            if name and proposed.get("embedding"):
                try:
                    matches = self._milvus.search_similar(
                        node_type=CONTENT_COLLECTION,
                        query_embedding=proposed["embedding"],
                        top_k=ENTITY_CANDIDATES,
                    )
                    for match in matches:
                        score, uid = match["score"], match["uuid"]
                        if 0 <= score < ENTITY_MATCH_THRESHOLD:
                            scores[uid] = min(score, scores.get(uid, score))
                except Exception:
                    if strict:
                        raise
                    logger.warning("Entity candidate search failed", exc_info=True)
                    scores.clear()
            distances.append(scores)

        ids = sorted({uid for scores in distances for uid in scores})
        try:
            live = {
                node["uuid"]: node
                for node in (self._hcg.get_nodes_batch(ids) if ids else [])
                if isinstance(node.get("name"), str)
            }
        except Exception:
            if strict:
                raise
            logger.warning("Entity candidate read failed", exc_info=True)
            live = {}

        candidates: list[list[dict]] = []
        anchors: set[str] = set()
        competing: list[set[str]] = []
        for name, scores in zip(names, distances, strict=True):
            group = [
                {**live[uid], "score": scores[uid]}
                for uid in sorted(scores, key=lambda key: (scores[key], key))
                if uid in live
            ]
            candidates.append(group)
            compatible = {n["uuid"] for n in group if n["name"].strip() == name}
            if len(compatible) == 1:
                anchors.update(compatible)
            elif len(compatible) > 1:
                competing.append(compatible)

        # Only a distinct, unambiguous companion can break a tie in _choose.
        if all(anchors.issubset(group) for group in competing):
            memory = {"status": "not_needed"}
        elif recognition is None:
            memory = {"status": "unavailable"}
        else:
            memory = recognition(names, candidates)
        mentions = []
        for name, group in zip(names, candidates, strict=True):
            selected, reason, support = _choose(name, group, anchors, memory)
            inspection: dict[str, Any] = {
                "recognition": reason,
                "memory_status": memory["status"],
                "supporting_event_ids": support,
                "stored_count": len(group),
                "candidate_uuids": [n["uuid"] for n in group],
            }
            if group:
                nearest = min(group, key=lambda n: n["score"])
                inspection.update(
                    nearest_uuid=nearest["uuid"], distance=nearest["score"]
                )
            if reason == "ambiguous":
                # A learned type and an instance can share a name vector.
                # Only live, compatible candidates count, after grounded recall.
                compatible_scores = sorted(
                    n["score"] for n in group if n["name"].strip() == name
                )
                inspection["tied_candidates"] = math.isclose(
                    compatible_scores[0], compatible_scores[1], abs_tol=1e-7
                )
            context = None
            if selected is not None:
                inspection.update(
                    selected_uuid=selected["uuid"], distance=selected["score"]
                )
                context = self._context_entry(selected, selected)
            mentions.append({"inspection": inspection, "context": context})
        return {"memory": memory, "mentions": mentions}

    def _resolve_node(
        self,
        proposed: dict,
        pending: dict[str, list[dict]],
        roots: dict,
        plan: dict,
        *,
        strict: bool,
    ) -> dict:
        name = proposed.get("name", "")
        if not isinstance(name, str) or not name.strip():
            return {"action": "skip"}
        name = name.strip()
        node_type = _realm_for(proposed.get("type"))
        collection = _collection_for(node_type)
        embedding = proposed.get("embedding")
        inspection = {
            **plan["inspection"],
            "collection": collection,
            "embedding_present": bool(embedding),
        }
        if embedding:
            siblings = pending.get(collection, [])
            inspection.update(
                pending_count=len(siblings),
                cutoff=ENTITY_MATCH_THRESHOLD,
                distance_measure="squared_l2",
                candidate_count=len(siblings) + inspection["stored_count"],
            )
            selected = inspection.get("selected_uuid")
            context = plan["context"]
            if inspection.get("tied_candidates"):
                return {"action": "ambiguous", "name": name, "inspection": inspection}
            if selected is None:
                # Same-proposal repeats are not visible in Milvus yet.
                compatible: dict[str, float] = {}
                for sibling in siblings:
                    distance = _squared_l2_distance(embedding, sibling["embedding"])
                    if not 0 <= distance < ENTITY_MATCH_THRESHOLD:
                        continue
                    if name == sibling["name"]:
                        compatible[sibling["uuid"]] = distance
                    if distance < inspection.get("distance", ENTITY_MATCH_THRESHOLD):
                        inspection.update(
                            nearest_uuid=sibling["uuid"], distance=distance
                        )
                        if inspection["recognition"] == "new":
                            inspection["recognition"] = "possible_alias"
                if len(compatible) == 1:
                    selected, distance = next(iter(compatible.items()))
                    inspection.update(
                        selected_uuid=selected,
                        distance=distance,
                        recognition="repeated",
                    )
                elif compatible:
                    inspection.update(
                        recognition="ambiguous",
                        pending_candidate_uuids=sorted(compatible),
                    )
            if selected:
                return {
                    "action": "reuse",
                    "uuid": selected,
                    "name": name,
                    "context": context,
                    "inspection": inspection,
                }
        return {
            "action": "create",
            "name": name,
            "type": node_type,
            "collection": collection,
            "uuid": str(uuid4()) if strict else None,
            "root": roots.get(node_type),
            "root_edge_uuid": str(uuid4()) if strict else None,
            "inspection": inspection,
        }

    def _create_node(
        self,
        proposal: dict,
        proposed: dict,
        decision: dict,
        attempt: _ProcessingAttempt | None,
        step: str,
    ) -> dict:
        node_props = {
            "raw_text": proposal.get("raw_text", ""),
            **_claim_properties(proposed),
            "hermes_type_hint": proposed.get("type"),
            "extraction_confidence": probability(proposal.get("confidence")),
        }
        derivation, provenance = _claim_provenance(proposal)
        node_props.update(provenance)
        allocated = decision["uuid"]
        extra: dict[str, Any] = {}
        if attempt is not None:
            node_props.update(attempt.marker(step))
            extra["uuid"] = allocated
            # If the graph commit landed but the receipt did not, leave its
            # created timestamp and subsequently refined properties untouched.
            existing = self._hcg.get_node(allocated)
            if existing is not None:
                if not attempt.verifies(existing, step):
                    raise ProposalProcessingError(
                        "allocated proposal node identity is occupied"
                    )
                return {"uuid": allocated}
        try:
            node_uuid = self._hcg.add_node(
                name=decision["name"],
                node_type=decision["type"],
                source=proposal.get("source_service", "hermes"),
                derivation=derivation,
                confidence=0.5,
                properties=node_props,
                **extra,
            )
        except Exception as error:
            if attempt is not None and not (
                isinstance(error, ValueError)
                and str(error).startswith("Node validation failed:")
            ):
                raise
            logger.warning("Proposal node rejected: %s", type(error).__name__)
            return {"uuid": None}
        if attempt is not None:
            if node_uuid != allocated:
                raise ProposalProcessingError("proposal node allocation changed")
            retained = self._hcg.get_node(allocated)
            if retained is None or not attempt.verifies(retained, step):
                raise ProposalProcessingError("proposal node write was not verified")
        return {"uuid": node_uuid}

    def _park_node(self, node_uuid: str, decision: dict, *, strict: bool) -> dict:
        root = decision["root"]
        if root is None:
            logger.warning(
                "ingest: realm %r has no catalog uuid; node left unparked",
                decision["type"],
            )
            return {"edge_uuid": None}
        extra = (
            {"edge_uuid": decision["root_edge_uuid"], "strict_initial": True}
            if strict
            else {}
        )
        edge_uuid = placement.attach(
            node_uuid,
            root,
            hcg=self._hcg,
            children_of={},
            placed_by="root_fallback",
            **extra,
        )
        if strict and not edge_uuid:
            retained = self._hcg.get_is_a_edges([node_uuid]).get(node_uuid, {})
            if len(retained) > 1 and all(retained.values()):
                return {"edge_uuids": sorted(retained.values())}
            raise ProposalProcessingError(
                "proposal node realm placement was not verified"
            )
        return {"edge_uuid": edge_uuid}

    def _edge_names(
        self, proposed_edges: list[dict], names: dict, *, strict: bool
    ) -> dict:
        unresolved = {
            name
            for edge in proposed_edges
            if edge.get("relation", "RELATED_TO") != _DEFERRED_TYPING_RELATION
            for name in (edge.get("source_name"), edge.get("target_name"))
            if name and name not in names
        }
        if not unresolved:
            return {}
        try:
            return {
                name: node["uuid"]
                for name, node in self._hcg.find_nodes_by_names(
                    list(unresolved)
                ).items()
                if node and node.get("uuid")
            }
        except Exception:
            if strict:
                raise
            logger.debug("Batch name resolution failed", exc_info=True)
            return {}

    def _resolve_edge(self, edge: dict, names: dict, *, strict: bool) -> dict:
        relation = edge.get("relation", "RELATED_TO")
        # Only the placement module defines upward IS_A links at ingestion.
        if relation == _DEFERRED_TYPING_RELATION:
            return {"action": "deferred_typing"}
        if not isinstance(relation, str) or not relation.strip():
            return {"action": "unresolved"}
        source = names.get(edge.get("source_name"))
        target = names.get(edge.get("target_name"))
        if not source or not target:
            return {"action": "unresolved"}
        edge_uuid = None
        if strict:
            # HCG reifies one edge per source/target/relation. Allocate its
            # identity before mutation, or retain the existing identity.
            matches = [
                candidate
                for candidate in self._hcg.query_edges_from(
                    source, include_withdrawn=True
                )
                if candidate.get("target") == target
                and candidate.get("relation") == relation
            ]
            if len(matches) > 1:
                raise ProposalProcessingError(
                    "ambiguous existing proposal edge identity"
                )
            if matches:
                if matches[0].get("withdrawn"):
                    return {"action": "deferred_typing"}
                edge_uuid = matches[0].get("id")
                if not edge_uuid:
                    raise ProposalProcessingError(
                        "existing proposal edge lacks identity"
                    )
            else:
                edge_uuid = str(uuid4())
        return {
            "action": "write",
            "source": source,
            "target": target,
            "relation": relation,
            "uuid": edge_uuid,
        }

    def _apply_reports(
        self,
        origin: str,
        mentions: list[dict[str, Any]],
        created: list[str],
        reports: list[tuple[dict, str | None, bool, str]],
        *,
        proposal: dict | None = None,
        attempt: _ProcessingAttempt | None = None,
    ) -> dict:
        """Credit exact directed claims once in the original receipt.

        A missing membership is a proposal for discovery. A direct membership
        with several peers can already receive its own evidence immediately.
        """
        names = resolved_names(mentions)
        resolved = [
            (claim, edge, key, supports, step)
            for edge, key, supports, step in reports
            if (claim := resolve(edge, names)) is not None
        ]
        children = {
            c.source
            for c, _, key, _, _ in resolved
            if key is None and c.relation == "IS_A"
        }
        children.difference_update(created)
        parents = self._hcg.get_is_a_edges(sorted(children)) if children else {}
        votes: dict[str, set[bool]] = {}
        pending: dict[Relationship, dict[bool, tuple[dict, str | None, str]]] = {}
        for claim, edge, key, supports, step in resolved:
            if key is None:
                if claim.source == claim.target or edge.get("bidirectional"):
                    continue
                if claim.relation == "IS_A":
                    key = parents.get(claim.source, {}).get(claim.target)
                pending.setdefault(claim, {}).setdefault(supports, (edge, key, step))
            if key:
                votes.setdefault(key, set()).add(supports)
            # Resolved identities already exist even if discovery must
            # establish the relationship. Only the edge vote is deferred.
            for endpoint in (claim.source, claim.target):
                votes.setdefault(endpoint, set()).add(True)

        if pending and proposal is not None and attempt is not None:
            _, provenance = _claim_provenance(proposal)
            for claim, positions in pending.items():
                if len(positions) != 1:
                    continue
                support, (edge, credited, step) = next(iter(positions.items()))
                ReportStore(self._hcg).stage(
                    claim,
                    supports=support,
                    credited=credited,
                    conversation=origin,
                    properties={
                        **_claim_properties(edge),
                        **provenance,
                        **attempt.marker(step),
                        "source_service": "hermes",
                        "extraction_confidence": probability(edge.get("confidence")),
                        "derivation": "observed",
                    },
                )
        claims = {key: next(iter(v)) for key, v in votes.items() if len(v) == 1}
        return self._hcg.apply_reports(claims, conversation_id=origin) if claims else {}

    def _write_edge(
        self,
        proposal: dict,
        edge: dict,
        decision: dict,
        attempt: _ProcessingAttempt | None,
        step: str,
    ) -> dict:
        properties = _claim_properties(edge)
        properties["extraction_confidence"] = probability(edge.get("confidence"))
        derivation, provenance = _claim_provenance(proposal)
        properties.update(provenance)
        properties["derivation"] = derivation
        properties["source_service"] = proposal.get("source_service", "hermes")
        allocated = decision["uuid"]
        extra: dict[str, Any] = {}
        if attempt is not None:
            properties.update(attempt.marker(step))
            extra["edge_uuid"] = allocated
            existing = self._hcg.get_edge(allocated)
            if existing is not None:
                if not self._edge_matches(existing, decision):
                    raise ProposalProcessingError(
                        "allocated proposal edge identity is occupied"
                    )
                if existing.get("withdrawn"):
                    return {"uuid": None}
                if attempt.verifies(existing, step):
                    return {"uuid": allocated}
                # The journal records this occurrence. An echo or a query
                # cannot replace an earlier report's provenance on the claim.
                if (
                    derivation == "imagined"
                    or properties.get("assertion") == "unasserted"
                    or (
                        (existing.get("properties") or {}).get("assertion")
                        in ("affirmed", "denied")
                        and reported_claim(edge) is None
                    )
                ):
                    return {"uuid": allocated}
        else:
            # Without an occurrence receipt, a replay or generated reply must
            # never replace provenance on a previously established claim.
            extra["preserve_existing"] = True
        try:
            edge_uuid = self._hcg.add_edge(
                source_uuid=decision["source"],
                target_uuid=decision["target"],
                relation=decision["relation"],
                bidirectional=edge.get("bidirectional", False),
                properties=properties,
                **extra,
            )
        except Exception as error:
            if attempt is not None and not (
                isinstance(error, ValueError)
                and str(error).startswith("Edge validation failed:")
            ):
                raise
            logger.warning("Proposal edge rejected: %s", type(error).__name__)
            return {"uuid": None}
        if attempt is not None:
            if edge_uuid != allocated:
                raise ProposalProcessingError("proposal edge resolution changed")
            retained = self._hcg.get_edge(allocated)
            if (
                not retained
                or not self._edge_matches(retained, decision)
                or not attempt.verifies(retained, step)
            ):
                raise ProposalProcessingError("proposal edge write was not verified")
        return {"uuid": edge_uuid}

    @staticmethod
    def _edge_matches(edge: dict, decision: dict) -> bool:
        return all(
            edge.get(key) == decision[key] for key in ("source", "target", "relation")
        )

    def _flush_embeddings(self, collection: str, batch: list[dict]) -> dict:
        self._milvus.batch_upsert_embeddings(
            node_type=collection,
            embeddings=[
                {k: v for k, v in record.items() if k != "name"} for record in batch
            ],
        )
        return {"persisted": True}

    def _process(
        self,
        proposal: dict,
        attempt: _ProcessingAttempt | None,
        recognition: RecognitionReader | None = None,
    ) -> dict:
        stored_ids: list[str] = []
        stored_edge_ids: list[str] = []
        resolved_mentions: list[dict[str, Any]] = []
        unresolved_names: set[str] = set()
        pending: dict[str, list[dict]] = {}
        strict = attempt is not None
        origin = report_origin(proposal, attempt.processing_id if attempt else None)
        reports: list[tuple[dict, str | None, bool, str]] = []

        with tracer.start_as_current_span(
            "proposal_processor.process",
            attributes={"proposal.id": proposal.get("proposal_id", "")},
        ):
            # Freeze the entire candidate set and AM decision before the first
            # graph mutation. A retry cannot use its own partial writes as evidence.
            plans = _step(
                attempt,
                "recognition",
                lambda: self._recognize(proposal, recognition, strict=strict),
            )
            context = _step(
                attempt,
                "context",
                lambda: self._initial_context(proposal, strict=strict),
            )
            relevant_context = list(context["relevant_context"])
            roots = _step(
                attempt, "realm_roots", lambda: self._realm_roots(strict=strict)
            )

            with tracer.start_as_current_span("proposal_processor.ingest_nodes"):
                for index, proposed in enumerate(proposal.get("proposed_nodes") or []):
                    key = f"node:{index}"
                    decision = _step(
                        attempt,
                        key,
                        lambda: self._resolve_node(
                            proposed,
                            pending,
                            roots,
                            plans["mentions"][index],
                            strict=strict,
                        ),
                    )
                    if decision["action"] == "skip":
                        continue
                    name = decision["name"]
                    if decision["action"] == "ambiguous":
                        # Suppress the name-only edge fallback as well.
                        unresolved_names.add(name)
                        continue
                    if decision["action"] == "reuse":
                        resolved_mentions.append(
                            {
                                "index": index,
                                "name": name,
                                "node_uuid": decision["uuid"],
                            }
                        )
                        match = decision["context"]
                        if match and not any(
                            item["node_uuid"] == decision["uuid"]
                            for item in relevant_context
                        ):
                            relevant_context.append(match)
                        continue
                    effect = self._graph_step(
                        attempt,
                        key + ":write",
                        lambda: self._create_node(
                            proposal, proposed, decision, attempt, key
                        ),
                    )
                    node_uuid = effect["uuid"]
                    if node_uuid is None:
                        continue
                    stored_ids.append(node_uuid)
                    resolved_mentions.append(
                        {"index": index, "name": name, "node_uuid": node_uuid}
                    )
                    self._graph_step(
                        attempt,
                        key + ":park",
                        lambda: self._park_node(node_uuid, decision, strict=strict),
                    )
                    embedding = proposed.get("embedding")
                    if embedding:
                        pending.setdefault(decision["collection"], []).append(
                            {
                                "uuid": node_uuid,
                                "name": name,
                                "embedding": embedding,
                                "model": proposed.get("model", "unknown"),
                            }
                        )

            with tracer.start_as_current_span("proposal_processor.ingest_edges"):
                proposed_edges = proposal.get("proposed_edges") or []
                # An edge supplies only names. Keep ambiguous names present
                # but unresolved so neither context nor fallback can pick one.
                names = dict(context["names"])
                mentioned: dict[str, set[str]] = {}
                for mention in resolved_mentions:
                    mentioned.setdefault(mention["name"], set()).add(
                        mention["node_uuid"]
                    )
                for name, identities in mentioned.items():
                    names[name] = (
                        next(iter(identities)) if len(identities) == 1 else None
                    )
                for name in unresolved_names:
                    names[name] = None
                names.update(
                    _step(
                        attempt,
                        "edge_names",
                        lambda: self._edge_names(proposed_edges, names, strict=strict),
                    )
                )
                dropped_unresolved = deferred_relationships = 0
                for index, edge in enumerate(proposed_edges):
                    key = f"edge:{index}"
                    decision = _step(
                        attempt,
                        key,
                        lambda: self._resolve_edge(edge, names, strict=strict),
                    )
                    position = reported_claim(edge) if origin else None
                    if decision["action"] == "deferred_typing":
                        deferred_relationships += 1
                        if position is not None:
                            reports.append((edge, None, position, key))
                        continue
                    if decision["action"] == "unresolved":
                        dropped_unresolved += 1
                        continue
                    effect = self._graph_step(
                        attempt,
                        key + ":write",
                        lambda: self._write_edge(
                            proposal, edge, decision, attempt, key
                        ),
                    )
                    edge_uuid = effect["uuid"]
                    if edge_uuid is None:
                        continue
                    stored_edge_ids.append(edge_uuid)
                    if position is not None:
                        reports.append((edge, edge_uuid, position, key))
                    embedding = edge.get("embedding")
                    if embedding:
                        pending.setdefault("Edge", []).append(
                            {
                                "uuid": edge_uuid,
                                "embedding": embedding,
                                "model": edge.get("model", "unknown"),
                            }
                        )
                if dropped_unresolved or deferred_relationships:
                    logger.info(
                        "Edge ingestion for proposal %s: received=%d created=%d "
                        "dropped_unresolved=%d deferred_relationships=%d errored=%d",
                        proposal.get("proposal_id", ""),
                        len(proposed_edges),
                        len(stored_edge_ids),
                        dropped_unresolved,
                        deferred_relationships,
                        len(proposed_edges)
                        - dropped_unresolved
                        - deferred_relationships
                        - len(stored_edge_ids),
                    )

            failures = {}
            for collection, batch in pending.items():
                if batch:
                    try:
                        _step(
                            attempt,
                            f"embedding:{collection}",
                            lambda: self._flush_embeddings(collection, batch),
                        )
                    except Exception as error:
                        logger.error(
                            "Batch embedding upsert failed for %s: %s",
                            collection,
                            error,
                        )
                        failures[collection] = str(error)
            if failures:
                if attempt is None:
                    # Legacy direct callers have no durable resolutions to replay.
                    # Preserve their historical rollback behavior.
                    self._rollback(stored_ids, stored_edge_ids)
                raise EmbeddingPersistenceError(
                    "Failed to persist embeddings to Milvus for "
                    f"{sorted(failures)}; ingestion did not complete",
                    failures=failures,
                )

            if origin and reports:
                # The receipt and all posterior changes share one transaction.
                self._graph_step(
                    attempt,
                    "confidence",
                    lambda: self._apply_reports(
                        origin,
                        resolved_mentions,
                        stored_ids,
                        reports,
                        proposal=proposal,
                        attempt=attempt,
                    ),
                )
            result = {
                "stored_node_ids": stored_ids,
                "stored_edge_ids": stored_edge_ids,
                "relevant_context": [
                    *relevant_context,
                    *context.get("reply_state", []),
                ],
            }
            if attempt is not None:
                result["resolved_mentions"] = resolved_mentions
                if attempt.check is not None:
                    attempt.check()
                result = attempt.store.complete(attempt.processing_id, result)
                self._notify_completed(
                    attempt.store, attempt.processing_id, result, proposal
                )
            elif stored_ids or stored_edge_ids:
                self._publish_batch_event(
                    stored_ids, stored_edge_ids, [], [], stored_ids
                )
            return result

    def _rollback(self, stored_ids: list[str], stored_edge_ids: list[str]) -> None:
        for uuid in (*stored_ids, *stored_edge_ids):
            try:
                self._hcg.delete_node(uuid)
            except Exception:
                logger.exception("Rollback: failed to delete graph object %s", uuid)
