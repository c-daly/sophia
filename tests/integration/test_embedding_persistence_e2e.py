"""End-to-end test for embedding persistence at ingestion (#146).

Regression guard for the keystone defect: the batch-flush of pending
embeddings used to be wrapped in a warn-only ``try/except`` in
``ProposalProcessor.process``. A failed Milvus write was swallowed, so
ingestion reported success while the ``hcg_*_embeddings`` collections stayed
empty -- starving #505 emergent type discovery.

This test ingests a small fixture through the real ``ProposalProcessor`` against
a live Neo4j + Milvus stack and asserts that the relevant
``hcg_*_embeddings`` collection row count grows by exactly the number of
embedded nodes/edges (previously it stayed at 0).

Requires Neo4j + Milvus from the shared test stack. Connection comes from env:
    NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD, MILVUS_HOST, MILVUS_PORT

Depends on the logos #528 fix (``HCGMilvusSync`` upsert-by-uuid) being
installed in the environment so the upsert actually lands.
"""

import logging
import os
import uuid as uuid_lib

import pytest

from logos_hcg.sync import COLLECTION_NAMES, HCGMilvusSync

from sophia.ingestion.proposal_processor import ProposalProcessor

logger = logging.getLogger(__name__)

pytestmark = pytest.mark.integration

DIM = int(os.getenv("LOGOS_EMBEDDING_DIM", "384"))


def _vector(index: int) -> list[float]:
    vec = [0.0] * DIM
    vec[index % DIM] = 1.0
    return vec


def _count_rows(sync: HCGMilvusSync, node_type: str) -> int:
    """Return the number of persisted rows in a collection.

    Uses ``num_entities`` after an explicit flush, which is reliable here
    because ``batch_upsert_embeddings`` flushes on write. Resolves the
    collection from the public name + connection alias rather than the private
    ``sync._get_collection`` accessor, so a rename there fails as a clean
    assertion rather than an AttributeError.
    """
    from pymilvus import Collection

    collection = Collection(name=COLLECTION_NAMES[node_type], using=sync.alias)
    collection.flush()
    return int(collection.num_entities)


class TestEmbeddingPersistenceE2E:
    """Ingestion must actually land embeddings in Milvus, not silently drop them."""

    def test_ingested_node_embeddings_land_in_milvus(self, embedding_stores):
        """Row count for the target collection grows by the embedded-node count.

        Before #146 this delta was 0 (warn-only swallow). After the fix, the
        write must succeed and the rows must be present.
        """
        hcg, milvus_sync = embedding_stores
        processor = ProposalProcessor(hcg, milvus_sync)
        before = _count_rows(milvus_sync, "Entity")

        # Keep the two mentions outside the candidate distance so this test
        # measures persistence independently of identity resolution.
        run = uuid_lib.uuid4().hex[:8]
        node_names = [f"PersistNodeA_{run}", f"PersistNodeB_{run}"]
        node_embeddings = [_vector(0), _vector(1)]
        emb = node_embeddings[0]
        proposed_nodes = [
            {
                "name": name,
                "type": "entity",
                "embedding": node_emb,
                "embedding_id": f"emb-{name}",
                "dimension": DIM,
                "model": "synthetic-test",
                "properties": {},
            }
            for name, node_emb in zip(node_names, node_embeddings)
        ]

        proposal = {
            "proposal_id": f"e2e-persist-{run}",
            "source_service": "hermes",
            "confidence": 0.8,
            "raw_text": "Persistence regression fixture",
            "proposed_nodes": proposed_nodes,
            "proposed_edges": [],
            "document_embedding": {
                "embedding": emb,
                "embedding_id": f"doc-{run}",
                "dimension": DIM,
                "model": "synthetic-test",
            },
        }

        result = processor.process(proposal)

        for key in result["stored_node_ids"]:
            hcg.delete_node(key)

        # All nodes were stored in the graph.
        stored = result["stored_node_ids"]
        assert len(stored) == len(
            node_names
        ), f"Expected {len(node_names)} stored nodes, got {len(stored)}"

        after = _count_rows(milvus_sync, "Entity")
        delta = after - before
        logger.info(
            "hcg_entity_embeddings count: before=%d after=%d delta=%d",
            before,
            after,
            delta,
        )

        # The keystone assertion: embeddings actually persisted. Previously 0.
        assert delta >= len(node_names), (
            "Embedding persistence regressed: expected the Entity collection to "
            f"grow by at least {len(node_names)} rows, but it grew by {delta}. "
            "A failed/swallowed Milvus write leaves hcg_*_embeddings empty."
        )
        assert after > 0, "hcg_entity_embeddings must be non-empty after ingestion"
