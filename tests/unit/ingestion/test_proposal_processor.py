"""Tests for ProposalProcessor -- cognitive intake of Hermes proposals."""

from unittest.mock import MagicMock


class TestProposalProcessor:
    def test_ingests_proposed_nodes(self):
        from sophia.ingestion.proposal_processor import ProposalProcessor

        mock_hcg = MagicMock()
        mock_hcg.add_node.return_value = "new-uuid"
        mock_milvus = MagicMock()
        mock_milvus.search_similar.return_value = []
        mock_milvus.find_nearest_types.return_value = [
            {"uuid": "type_entity", "score": 0.1},
        ]

        processor = ProposalProcessor(hcg_client=mock_hcg, milvus_sync=mock_milvus)
        result = processor.process(
            {
                "proposal_id": "p1",
                "proposed_nodes": [
                    {
                        "name": "Paris",
                        "type": "GPE",
                        "embedding": [0.1] * 384,
                        "embedding_id": "emb-1",
                        "dimension": 384,
                        "model": "all-MiniLM-L6-v2",
                        "properties": {},
                    }
                ],
                "document_embedding": {
                    "embedding": [0.5] * 384,
                    "embedding_id": "doc-1",
                    "dimension": 384,
                    "model": "all-MiniLM-L6-v2",
                },
                "raw_text": "Tell me about Paris",
                "source_service": "hermes",
                "confidence": 0.7,
                "metadata": {},
            }
        )

        assert len(result["stored_node_ids"]) == 1
        # add_node called once: only the entity. No type-definition is minted at
        # ingest now -- the realm roots are seeded and membership is the IS_A edge.
        assert mock_hcg.add_node.call_count == 1
        # Embeddings should be batched, not individually upserted
        mock_milvus.upsert_embedding.assert_not_called()
        mock_milvus.batch_upsert_embeddings.assert_called()

    def test_returns_relevant_context(self):
        from sophia.ingestion.proposal_processor import ProposalProcessor

        mock_hcg = MagicMock()
        mock_hcg.get_nodes_batch.return_value = [
            {
                "uuid": "existing-uuid",
                "name": "France",
                "type": "entity",
                "properties": {"capital": "Paris"},
            },
        ]
        mock_milvus = MagicMock()
        mock_milvus.search_similar.return_value = [
            {"uuid": "existing-uuid", "score": 0.15},
        ]

        processor = ProposalProcessor(hcg_client=mock_hcg, milvus_sync=mock_milvus)
        result = processor.process(
            {
                "proposal_id": "p1",
                "proposed_nodes": [],
                "document_embedding": {
                    "embedding": [0.5] * 384,
                    "embedding_id": "doc-1",
                    "dimension": 384,
                    "model": "all-MiniLM-L6-v2",
                },
                "raw_text": "Tell me about France",
                "source_service": "hermes",
                "confidence": 0.7,
                "metadata": {},
            }
        )

        assert len(result["relevant_context"]) >= 1
        assert result["relevant_context"][0]["name"] == "France"

    def test_skips_creation_when_similar_entity_exists(self):
        """Sophia should not create a duplicate when a similar node exists."""
        from sophia.ingestion.proposal_processor import ProposalProcessor

        mock_hcg = MagicMock()
        mock_hcg.get_node.return_value = {
            "uuid": "existing-paris",
            "name": "Paris",
            "type": "location",
            "properties": {},
        }
        mock_hcg.get_nodes_batch.return_value = []
        mock_milvus = MagicMock()
        # Document-level search returns nothing, but entity-level returns a match
        mock_milvus.search_similar.side_effect = [
            [],  # Entity doc search
            [],  # Concept doc search
            [],  # State doc search
            [],  # Process doc search
            [
                {"uuid": "existing-paris", "score": 0.2}
            ],  # entity match (below threshold)
        ]
        mock_milvus.find_nearest_types.return_value = [
            {"uuid": "type_location", "score": 0.1},
        ]

        processor = ProposalProcessor(hcg_client=mock_hcg, milvus_sync=mock_milvus)
        result = processor.process(
            {
                "proposal_id": "p1",
                "proposed_nodes": [
                    {
                        "name": "Paris",
                        "type": "location",
                        "embedding": [0.1] * 384,
                        "embedding_id": "emb-1",
                        "dimension": 384,
                        "model": "all-MiniLM-L6-v2",
                        "properties": {},
                    }
                ],
                "document_embedding": {
                    "embedding": [0.5] * 384,
                    "embedding_id": "doc-1",
                    "dimension": 384,
                    "model": "all-MiniLM-L6-v2",
                },
                "raw_text": "Tell me about Paris",
                "source_service": "hermes",
                "confidence": 0.7,
                "metadata": {},
            }
        )

        # Node should NOT be created -- existing match found
        assert result["stored_node_ids"] == []
        mock_hcg.add_node.assert_not_called()
        # Existing node should appear in context
        assert any(
            c["node_uuid"] == "existing-paris" for c in result["relevant_context"]
        )

    def test_same_entity_twice_in_one_ingest_yields_one_node(self):
        """A repeated entity within a single ingest must not double the node count.

        Acceptance criterion for #148: when the same entity is proposed twice in
        one proposal -- with (near-)identical embeddings -- exactly one graph
        node is created. The Milvus dedup search cannot catch this because the
        first node's embedding is only flushed to the index AFTER the node loop
        completes, so ``search_similar`` returns no match for the second mention
        (modeled here as []). Dedup must instead compare the second mention's
        embedding against the in-process embeddings of nodes already created in
        this same ingest (L2 distance below ENTITY_MATCH_THRESHOLD => reuse).
        Identity is embedding-based, never name-based: Sophia is non-linguistic.
        """
        from sophia.ingestion.proposal_processor import ProposalProcessor

        mock_hcg = MagicMock()
        # Distinct uuids per add_node call: the bug mints a second entity uuid.
        mock_hcg.add_node.side_effect = [f"uuid-{i}" for i in range(10)]
        mock_hcg.get_node.return_value = None

        mock_milvus = MagicMock()
        # Empty index throughout: the first node's embedding has not been flushed
        # yet when the second mention is processed, so the search misses it. The
        # in-process embedding dedup must catch it instead.
        mock_milvus.search_similar.return_value = []
        mock_milvus.find_nearest_types.return_value = [
            {"uuid": "type_entity", "score": 0.1},
        ]

        processor = ProposalProcessor(hcg_client=mock_hcg, milvus_sync=mock_milvus)
        node = {
            "name": "Plate Tectonics",
            "type": "entity",
            "embedding": [0.1] * 384,
            "embedding_id": "emb-1",
            "dimension": 384,
            "model": "all-MiniLM-L6-v2",
            "properties": {},
        }
        result = processor.process(
            {
                "proposal_id": "p-dup",
                "source_service": "hermes",
                "confidence": 0.7,
                "raw_text": "Plate tectonics, plate tectonics.",
                # Same entity (identical embedding) proposed twice in one ingest.
                "proposed_nodes": [dict(node), dict(node)],
                "proposed_edges": [],
            }
        )

        # Exactly one entity node, despite two mentions.
        assert len(result["stored_node_ids"]) == 1, (
            f"expected 1 entity node, got {len(result['stored_node_ids'])}: "
            f"{result['stored_node_ids']}"
        )
        # The repeat resolves to the already-created node's uuid (no new uuid).
        entity_add_calls = [
            c
            for c in mock_hcg.add_node.call_args_list
            if c.kwargs.get("name") == "Plate Tectonics"
        ]
        assert len(entity_add_calls) == 1, (
            f"add_node called {len(entity_add_calls)} times for the repeated "
            "entity; expected exactly 1"
        )

    def test_same_entity_twice_without_embeddings_yields_two_nodes(self):
        """Embedding-less repeats are NOT deduped within ingest -- by design.

        A node with no embedding carries no meaning signal, so within-ingest
        dedup (which is embedding-based, #148) deliberately does not collapse it.
        Two embedding-less mentions of the same name therefore create TWO nodes;
        any later consolidation is the downstream resolver's job, not the
        recorder's. This test pins that intent so it is explicit rather than a
        silent regression -- and guards against any name-based fallback creeping
        back in (Sophia is non-linguistic; identity is never name-based).
        """
        from sophia.ingestion.proposal_processor import ProposalProcessor

        mock_hcg = MagicMock()
        mock_hcg.add_node.side_effect = [f"uuid-{i}" for i in range(10)]
        mock_hcg.get_node.return_value = None

        mock_milvus = MagicMock()
        mock_milvus.search_similar.return_value = []
        mock_milvus.find_nearest_types.return_value = [
            {"uuid": "type_entity", "score": 0.1},
        ]

        processor = ProposalProcessor(hcg_client=mock_hcg, milvus_sync=mock_milvus)
        # No "embedding" key: these mentions have no meaning signal.
        node = {
            "name": "Plate Tectonics",
            "type": "entity",
            "properties": {},
        }
        result = processor.process(
            {
                "proposal_id": "p-dup-noemb",
                "source_service": "hermes",
                "confidence": 0.7,
                "raw_text": "Plate tectonics, plate tectonics.",
                "proposed_nodes": [dict(node), dict(node)],
                "proposed_edges": [],
            }
        )

        # Two nodes: embedding-less repeats are deferred to the resolver.
        assert len(result["stored_node_ids"]) == 2, (
            f"expected 2 nodes (no within-ingest dedup without embeddings), got "
            f"{len(result['stored_node_ids'])}: {result['stored_node_ids']}"
        )
        entity_add_calls = [
            c
            for c in mock_hcg.add_node.call_args_list
            if c.kwargs.get("name") == "Plate Tectonics"
        ]
        assert len(entity_add_calls) == 2, (
            f"add_node called {len(entity_add_calls)} times for the repeated "
            "embedding-less entity; expected exactly 2 (no name-based dedup)"
        )

    def test_skips_empty_name_nodes(self):
        from sophia.ingestion.proposal_processor import ProposalProcessor

        mock_hcg = MagicMock()
        mock_milvus = MagicMock()
        mock_milvus.search_similar.return_value = []

        processor = ProposalProcessor(hcg_client=mock_hcg, milvus_sync=mock_milvus)
        result = processor.process(
            {
                "proposal_id": "p1",
                "proposed_nodes": [
                    {
                        "name": "",
                        "type": "X",
                        "embedding": [0.1] * 384,
                        "embedding_id": "e1",
                        "dimension": 384,
                        "model": "m",
                        "properties": {},
                    }
                ],
                "document_embedding": None,
                "raw_text": "",
                "source_service": "hermes",
                "confidence": 0.7,
                "metadata": {},
            }
        )

        assert result["stored_node_ids"] == []
        mock_hcg.add_node.assert_not_called()

    def test_edge_neo4j_fallback_lookup(self):
        """Edges should batch-resolve unresolved names via find_nodes_by_names."""
        from sophia.ingestion.proposal_processor import ProposalProcessor

        mock_hcg = MagicMock()
        mock_hcg.add_node.return_value = "new-uuid"
        mock_hcg.add_edge.return_value = "edge-uuid"
        # Batch resolution returns a match for "France"
        mock_hcg.find_nodes_by_names.return_value = {
            "France": {"uuid": "neo4j-target-uuid"},
        }
        mock_milvus = MagicMock()
        mock_milvus.search_similar.return_value = []
        mock_milvus.find_nearest_types.return_value = [
            {"uuid": "type_location", "score": 0.1},
        ]

        processor = ProposalProcessor(hcg_client=mock_hcg, milvus_sync=mock_milvus)
        result = processor.process(
            {
                "proposal_id": "p1",
                "proposed_nodes": [
                    {
                        "name": "Paris",
                        "type": "location",
                        "embedding": [0.1] * 384,
                        "embedding_id": "emb-1",
                        "dimension": 384,
                        "model": "all-MiniLM-L6-v2",
                        "properties": {},
                    }
                ],
                "proposed_edges": [
                    {
                        "source_name": "Paris",
                        "target_name": "France",
                        "relation": "LOCATED_IN",
                        "confidence": 0.8,
                    }
                ],
                "document_embedding": None,
                "raw_text": "Paris is in France",
                "source_service": "hermes",
                "confidence": 0.7,
                "metadata": {},
            }
        )

        # Should have resolved "France" via batch find_nodes_by_names
        assert len(result["stored_edge_ids"]) == 1
        # Exclude the ingest realm-park lookup (entity/concept/process); the edge
        # names must be batch-resolved in a single call.
        edge_lookups = [
            c
            for c in mock_hcg.find_nodes_by_names.call_args_list
            if (c.args[0] if c.args else c.kwargs.get("names"))
            != ["entity", "concept", "process"]
        ]
        assert len(edge_lookups) == 1
        # Individual find_node_by_name should NOT be called
        mock_hcg.find_node_by_name.assert_not_called()

    def test_edge_batch_name_resolution(self):
        """Unresolved names trigger find_nodes_by_names batch call, not individual find_node_by_name."""
        from sophia.ingestion.proposal_processor import ProposalProcessor

        mock_hcg = MagicMock()
        mock_hcg.add_node.return_value = "new-uuid"
        mock_hcg.add_edge.return_value = "edge-uuid"
        # Batch resolves both "France" and "Europe"
        mock_hcg.find_nodes_by_names.return_value = {
            "France": {"uuid": "france-uuid"},
            "Europe": {"uuid": "europe-uuid"},
        }
        mock_milvus = MagicMock()
        mock_milvus.search_similar.return_value = []
        mock_milvus.find_nearest_types.return_value = [
            {"uuid": "type_location", "score": 0.1},
        ]

        processor = ProposalProcessor(hcg_client=mock_hcg, milvus_sync=mock_milvus)
        result = processor.process(
            {
                "proposal_id": "p1",
                "proposed_nodes": [
                    {
                        "name": "Paris",
                        "type": "location",
                        "embedding": [0.1] * 384,
                        "embedding_id": "emb-1",
                        "dimension": 384,
                        "model": "all-MiniLM-L6-v2",
                        "properties": {},
                    }
                ],
                "proposed_edges": [
                    {
                        "source_name": "Paris",
                        "target_name": "France",
                        "relation": "LOCATED_IN",
                        "confidence": 0.8,
                    },
                    {
                        "source_name": "France",
                        "target_name": "Europe",
                        "relation": "PART_OF",
                        "confidence": 0.7,
                    },
                ],
                "document_embedding": None,
                "raw_text": "Paris is in France, part of Europe",
                "source_service": "hermes",
                "confidence": 0.7,
                "metadata": {},
            }
        )

        # Both edges should be created
        assert len(result["stored_edge_ids"]) == 2
        # Batch call made once with both unresolved names (excluding the ingest
        # realm-park lookup of entity/concept/process).
        edge_lookups = [
            c
            for c in mock_hcg.find_nodes_by_names.call_args_list
            if (c.args[0] if c.args else c.kwargs.get("names"))
            != ["entity", "concept", "process"]
        ]
        assert len(edge_lookups) == 1
        assert set(edge_lookups[0].args[0]) == {"France", "Europe"}
        # No individual lookups
        mock_hcg.find_node_by_name.assert_not_called()

    def test_is_a_edges_dropped_deferring_typing_to_emergence(self):
        """Ingest must NOT create IS_A edges: specific typing is deferred to
        emergence/drainage, which reparents the realm-park IS_A onto a minted
        type. Creating an IS_A here would mint a positional type at ingest and
        leave the node with two upward IS_A edges. Non-IS_A relations are
        unaffected. (#217)"""
        from sophia.ingestion.proposal_processor import ProposalProcessor

        mock_hcg = MagicMock()
        mock_hcg.add_node.return_value = "new-uuid"
        mock_hcg.add_edge.return_value = "edge-uuid"
        mock_hcg.query_edges_from.return_value = []  # loose node: no existing parent
        mock_hcg.find_nodes_by_names.return_value = {
            "entity": {"uuid": "realm-entity-uuid"},
            "marine mammal": {"uuid": "mm-uuid"},
            "ocean": {"uuid": "ocean-uuid"},
        }
        mock_milvus = MagicMock()
        mock_milvus.search_similar.return_value = []
        mock_milvus.find_nearest_types.return_value = []

        processor = ProposalProcessor(hcg_client=mock_hcg, milvus_sync=mock_milvus)
        result = processor.process(
            {
                "proposal_id": "p1",
                "proposed_nodes": [
                    {
                        "name": "narwhal",
                        "type": "entity",
                        "embedding": [0.1] * 384,
                        "embedding_id": "emb-1",
                        "dimension": 384,
                        "model": "all-MiniLM-L6-v2",
                        "properties": {},
                    }
                ],
                "proposed_edges": [
                    {
                        "source_name": "narwhal",
                        "target_name": "marine mammal",
                        "relation": "IS_A",
                        "confidence": 0.9,
                    },
                    {
                        "source_name": "narwhal",
                        "target_name": "ocean",
                        "relation": "LIVES_IN",
                        "confidence": 0.8,
                    },
                ],
                "document_embedding": None,
                "raw_text": "The narwhal is a marine mammal that lives in the ocean.",
                "source_service": "hermes",
                "confidence": 0.8,
                "metadata": {},
            }
        )

        # Exactly one upward IS_A is created -- the realm-park edge to the realm
        # root (via placement.attach, a positional add_edge) -- while the LLM's
        # proposed IS_A (narwhal -> marine mammal) is dropped. Non-IS_A relations
        # survive. (#217)
        def _rel(c):
            return c.kwargs.get("relation") or (c.args[2] if len(c.args) > 2 else None)

        def _tgt(c):
            return c.kwargs.get("target_uuid") or (
                c.args[1] if len(c.args) > 1 else None
            )

        edges = [(_rel(c), _tgt(c)) for c in mock_hcg.add_edge.call_args_list]
        # realm-park IS_A to the realm root lands:
        assert ("IS_A", "realm-entity-uuid") in edges
        # the proposed IS_A (-> marine mammal) is dropped, never created:
        assert ("IS_A", "mm-uuid") not in edges
        # the non-IS_A relation survives:
        assert ("LIVES_IN", "ocean-uuid") in edges
        # only the non-IS_A proposed edge is stored from the proposed_edges loop:
        assert len(result["stored_edge_ids"]) == 1

    def test_edge_batch_resolution_failure_graceful(self):
        """Batch resolution failure should skip unresolved edges, not crash."""
        from sophia.ingestion.proposal_processor import ProposalProcessor

        mock_hcg = MagicMock()
        mock_hcg.add_node.return_value = "new-uuid"
        mock_hcg.add_edge.return_value = "edge-uuid"
        # Batch resolution raises an exception
        mock_hcg.find_nodes_by_names.side_effect = Exception("Neo4j connection failed")
        mock_milvus = MagicMock()
        mock_milvus.search_similar.return_value = []
        mock_milvus.find_nearest_types.return_value = [
            {"uuid": "type_location", "score": 0.1},
        ]

        processor = ProposalProcessor(hcg_client=mock_hcg, milvus_sync=mock_milvus)
        result = processor.process(
            {
                "proposal_id": "p1",
                "proposed_nodes": [
                    {
                        "name": "Paris",
                        "type": "location",
                        "embedding": [0.1] * 384,
                        "embedding_id": "emb-1",
                        "dimension": 384,
                        "model": "all-MiniLM-L6-v2",
                        "properties": {},
                    }
                ],
                "proposed_edges": [
                    {
                        "source_name": "Paris",
                        "target_name": "France",
                        "relation": "LOCATED_IN",
                        "confidence": 0.8,
                    }
                ],
                "document_embedding": None,
                "raw_text": "Paris is in France",
                "source_service": "hermes",
                "confidence": 0.7,
                "metadata": {},
            }
        )

        # Edge should be skipped (France unresolved), but no crash
        assert result["stored_edge_ids"] == []
        # Nodes should still be processed fine
        assert len(result["stored_node_ids"]) == 1

    def test_edge_no_unresolved_names(self):
        """When all edge names are already in name_to_uuid, find_nodes_by_names is not called."""
        from sophia.ingestion.proposal_processor import ProposalProcessor

        mock_hcg = MagicMock()
        mock_hcg.add_node.return_value = "new-uuid"
        mock_hcg.add_edge.return_value = "edge-uuid"
        mock_milvus = MagicMock()
        mock_milvus.search_similar.return_value = []
        mock_milvus.find_nearest_types.return_value = [
            {"uuid": "type_entity", "score": 0.1},
        ]

        processor = ProposalProcessor(hcg_client=mock_hcg, milvus_sync=mock_milvus)
        result = processor.process(
            {
                "proposal_id": "p1",
                "proposed_nodes": [
                    {
                        "name": "A",
                        "type": "entity",
                        "embedding": [0.1] * 384,
                        "embedding_id": "e1",
                        "dimension": 384,
                        "model": "m",
                        "properties": {},
                    },
                    {
                        "name": "B",
                        "type": "entity",
                        "embedding": [0.2] * 384,
                        "embedding_id": "e2",
                        "dimension": 384,
                        "model": "m",
                        "properties": {},
                    },
                ],
                "proposed_edges": [
                    {
                        "source_name": "A",
                        "target_name": "B",
                        "relation": "KNOWS",
                        "confidence": 0.9,
                    }
                ],
                "document_embedding": None,
                "raw_text": "",
                "source_service": "hermes",
                "confidence": 0.7,
                "metadata": {},
            }
        )

        # Both A and B were just created, so no edge batch resolution is needed
        # (the only find_nodes_by_names call is the ingest realm-park lookup).
        assert len(result["stored_edge_ids"]) == 1
        edge_lookups = [
            c
            for c in mock_hcg.find_nodes_by_names.call_args_list
            if (c.args[0] if c.args else c.kwargs.get("names"))
            != ["entity", "concept", "process"]
        ]
        assert edge_lookups == []

    def test_edge_properties_cannot_overwrite_reserved_keys(self):
        """Untrusted properties must not overwrite uuid, source, target, relation."""
        from sophia.ingestion.proposal_processor import ProposalProcessor

        mock_hcg = MagicMock()
        mock_hcg.add_node.return_value = "new-uuid"
        mock_hcg.add_edge.return_value = "edge-uuid"
        mock_milvus = MagicMock()
        mock_milvus.search_similar.return_value = []
        mock_milvus.find_nearest_types.return_value = [
            {"uuid": "type_entity", "score": 0.1},
        ]

        processor = ProposalProcessor(hcg_client=mock_hcg, milvus_sync=mock_milvus)
        result = processor.process(
            {
                "proposal_id": "p1",
                "proposed_nodes": [
                    {
                        "name": "A",
                        "type": "entity",
                        "embedding": [0.1] * 384,
                        "embedding_id": "e1",
                        "dimension": 384,
                        "model": "m",
                        "properties": {},
                    },
                    {
                        "name": "B",
                        "type": "entity",
                        "embedding": [0.2] * 384,
                        "embedding_id": "e2",
                        "dimension": 384,
                        "model": "m",
                        "properties": {},
                    },
                ],
                "proposed_edges": [
                    {
                        "source_name": "A",
                        "target_name": "B",
                        "relation": "KNOWS",
                        "confidence": 0.9,
                        "properties": {
                            "uuid": "EVIL",
                            "source": "EVIL",
                            "target": "EVIL",
                            "relation": "EVIL",
                            "safe_key": "safe_value",
                        },
                    }
                ],
                "document_embedding": None,
                "raw_text": "",
                "source_service": "hermes",
                "confidence": 0.7,
                "metadata": {},
            }
        )

        assert len(result["stored_edge_ids"]) == 1
        # Verify properties passed to add_edge do not contain reserved keys
        # Find the KNOWS edge call
        knows_call = None
        for c in mock_hcg.add_edge.call_args_list:
            if c.kwargs.get("relation") == "KNOWS" or (
                len(c.args) > 2 and c.args[2] == "KNOWS"
            ):
                knows_call = c
                break
        assert knows_call is not None
        props = knows_call.kwargs.get("properties", {})
        assert "uuid" not in props
        assert "source" not in props
        assert "target" not in props
        assert "relation" not in props
        assert props.get("safe_key") == "safe_value"


class TestBatchEmbeddings:
    """Tests for batch embedding upsert behavior in ProposalProcessor."""

    def _make_processor(self, mock_hcg=None, mock_milvus=None):
        """Helper to create a processor with sensible mock defaults."""
        if mock_hcg is None:
            mock_hcg = MagicMock()
        if mock_milvus is None:
            mock_milvus = MagicMock()
        mock_milvus.search_similar.return_value = []
        mock_milvus.find_nearest_types.return_value = [
            {"uuid": "type_entity", "score": 0.1},
        ]
        from sophia.ingestion.proposal_processor import ProposalProcessor

        return (
            ProposalProcessor(hcg_client=mock_hcg, milvus_sync=mock_milvus),
            mock_hcg,
            mock_milvus,
        )

    def _make_node(
        self, name, node_type="entity", embedding=None, model="all-MiniLM-L6-v2"
    ):
        """Helper to create a proposed node dict."""
        return {
            "name": name,
            "type": node_type,
            "embedding": embedding or [0.1] * 384,
            "embedding_id": "emb-" + name,
            "dimension": 384,
            "model": model,
            "properties": {},
        }

    def _make_proposal(self, nodes=None, edges=None, doc_embedding=None):
        """Helper to create a proposal dict."""
        return {
            "proposal_id": "test-batch",
            "proposed_nodes": nodes or [],
            "proposed_edges": edges or [],
            "document_embedding": doc_embedding,
            "raw_text": "test text",
            "source_service": "hermes",
            "confidence": 0.7,
            "metadata": {},
        }

    def test_node_embeddings_batched_not_individual(self):
        """Individual upsert_embedding should never be called; batch_upsert_embeddings used instead."""
        mock_hcg = MagicMock()
        mock_hcg.add_node.return_value = "uuid-1"
        processor, _, mock_milvus = self._make_processor(mock_hcg=mock_hcg)

        proposal = self._make_proposal(nodes=[self._make_node("Alpha")])
        processor.process(proposal)

        mock_milvus.upsert_embedding.assert_not_called()
        mock_milvus.batch_upsert_embeddings.assert_called()

    def test_edge_embeddings_batched_to_edge_collection(self):
        """Edge embeddings should be batched into the Edge collection."""
        mock_hcg = MagicMock()
        mock_hcg.add_node.side_effect = ["uuid-a", "type-def-a", "uuid-b", "type-def-b"]
        mock_hcg.add_edge.return_value = "edge-uuid-1"
        mock_milvus = MagicMock()
        mock_milvus.search_similar.return_value = []
        mock_milvus.find_nearest_types.return_value = [
            {"uuid": "type_entity", "score": 0.1},
        ]

        from sophia.ingestion.proposal_processor import ProposalProcessor

        processor = ProposalProcessor(hcg_client=mock_hcg, milvus_sync=mock_milvus)

        proposal = self._make_proposal(
            nodes=[
                self._make_node("A"),
                self._make_node("B"),
            ],
            edges=[
                {
                    "source_name": "A",
                    "target_name": "B",
                    "relation": "RELATED_TO",
                    "confidence": 0.8,
                    "embedding": [0.3] * 384,
                    "model": "all-MiniLM-L6-v2",
                },
            ],
        )
        processor.process(proposal)

        mock_milvus.upsert_embedding.assert_not_called()

        batch_calls = mock_milvus.batch_upsert_embeddings.call_args_list
        edge_calls = [
            c
            for c in batch_calls
            if (c.kwargs.get("node_type") or (c.args[0] if c.args else None)) == "Edge"
        ]
        assert len(edge_calls) == 1
        edge_batch = edge_calls[0].kwargs.get("embeddings")
        if edge_batch is None and len(edge_calls[0].args) > 1:
            edge_batch = edge_calls[0].args[1]
        assert len(edge_batch) == 1
        assert edge_batch[0]["uuid"] == "edge-uuid-1"
        assert edge_batch[0]["model"] == "all-MiniLM-L6-v2"

    def test_batch_upsert_failure_propagates(self):
        """A failed Milvus embedding write must NOT be silently swallowed.

        Regression for #146: previously the flush wrapped batch_upsert in a
        warn-only except, so a failed write was swallowed and ingestion
        reported success while hcg_*_embeddings stayed empty. The failure must
        now propagate as EmbeddingPersistenceError so the caller sees it.
        """
        import pytest

        mock_hcg = MagicMock()
        mock_hcg.add_node.return_value = "uuid-1"
        mock_milvus = MagicMock()
        mock_milvus.search_similar.return_value = []
        mock_milvus.find_nearest_types.return_value = [
            {"uuid": "type_entity", "score": 0.1},
        ]
        mock_milvus.batch_upsert_embeddings.side_effect = RuntimeError(
            "Milvus connection lost"
        )

        from sophia.ingestion.proposal_processor import (
            EmbeddingPersistenceError,
            ProposalProcessor,
        )

        processor = ProposalProcessor(hcg_client=mock_hcg, milvus_sync=mock_milvus)

        proposal = self._make_proposal(nodes=[self._make_node("Gamma")])

        with pytest.raises(EmbeddingPersistenceError) as exc_info:
            processor.process(proposal)

        # The failing collection and its underlying error are surfaced.
        assert "Entity" in exc_info.value.failures
        assert "Milvus connection lost" in exc_info.value.failures["Entity"]
        # The write was actually attempted, not skipped.
        mock_milvus.batch_upsert_embeddings.assert_called()
        # Partial graph writes are rolled back so the batch is cleanly retryable
        # (an orphaned node with no embedding would otherwise dup on retry).
        mock_hcg.delete_node.assert_called_once_with("uuid-1")

    def test_rollback_also_deletes_edges(self):
        """On embedding failure, stored edges are rolled back too, not just nodes.

        Edges are reified as Node entities; an edge between two pre-existing nodes
        isn't removed by deleting the batch's new nodes, so it must be deleted by
        its own uuid (gemini asked to roll back stored_edge_ids).
        """
        import pytest

        mock_hcg = MagicMock()
        mock_hcg.add_node.return_value = "node-1"
        mock_hcg.add_edge.return_value = "edge-1"
        mock_hcg.find_nodes_by_names.return_value = {"France": {"uuid": "france-uuid"}}
        mock_milvus = MagicMock()
        mock_milvus.search_similar.return_value = []
        mock_milvus.find_nearest_types.return_value = [
            {"uuid": "type_location", "score": 0.1},
        ]
        mock_milvus.batch_upsert_embeddings.side_effect = RuntimeError("Milvus down")

        from sophia.ingestion.proposal_processor import (
            EmbeddingPersistenceError,
            ProposalProcessor,
        )

        processor = ProposalProcessor(hcg_client=mock_hcg, milvus_sync=mock_milvus)
        proposal = {
            "proposal_id": "p-rollback",
            "proposed_nodes": [
                {
                    "name": "Paris",
                    "type": "location",
                    "embedding": [0.1] * 384,
                    "embedding_id": "emb-1",
                    "dimension": 384,
                    "model": "all-MiniLM-L6-v2",
                    "properties": {},
                }
            ],
            "proposed_edges": [
                {
                    "source_name": "Paris",
                    "target_name": "France",
                    "relation": "LOCATED_IN",
                    "confidence": 0.8,
                }
            ],
        }

        with pytest.raises(EmbeddingPersistenceError):
            processor.process(proposal)

        deleted = {c.args[0] for c in mock_hcg.delete_node.call_args_list}
        assert "node-1" in deleted, "stored node not rolled back"
        assert "edge-1" in deleted, "stored edge not rolled back"

    def test_no_embeddings_skips_batch_call(self):
        """If no nodes have embeddings, batch_upsert_embeddings should not be called."""
        mock_hcg = MagicMock()
        mock_hcg.add_node.return_value = "uuid-1"
        mock_milvus = MagicMock()
        mock_milvus.search_similar.return_value = []

        from sophia.ingestion.proposal_processor import ProposalProcessor

        processor = ProposalProcessor(hcg_client=mock_hcg, milvus_sync=mock_milvus)

        node_no_embedding = {
            "name": "NoEmbed",
            "type": "entity",
            "embedding": None,
            "embedding_id": "e1",
            "dimension": 384,
            "model": "m",
            "properties": {},
        }
        proposal = self._make_proposal(nodes=[node_no_embedding])
        processor.process(proposal)

        mock_milvus.batch_upsert_embeddings.assert_not_called()

    def test_batch_contains_correct_embedding_data(self):
        """Verify the batch payload has the right uuid, embedding, and model."""
        mock_hcg = MagicMock()
        mock_hcg.add_node.side_effect = ["uuid-X", "type-def-X"]
        mock_milvus = MagicMock()
        mock_milvus.search_similar.return_value = []
        mock_milvus.find_nearest_types.return_value = [
            {"uuid": "type_entity", "score": 0.1},
        ]

        from sophia.ingestion.proposal_processor import ProposalProcessor

        processor = ProposalProcessor(hcg_client=mock_hcg, milvus_sync=mock_milvus)

        test_embedding = [0.42] * 384
        proposal = self._make_proposal(
            nodes=[
                self._make_node("X", embedding=test_embedding, model="test-model"),
            ]
        )
        processor.process(proposal)

        batch_calls = mock_milvus.batch_upsert_embeddings.call_args_list
        assert len(batch_calls) >= 1
        found = False
        for c in batch_calls:
            node_type = c.kwargs.get("node_type")
            if node_type is None and c.args:
                node_type = c.args[0]
            if node_type == "Entity":
                embeddings_arg = c.kwargs.get("embeddings")
                if embeddings_arg is None and len(c.args) > 1:
                    embeddings_arg = c.args[1]
                assert len(embeddings_arg) == 1
                assert embeddings_arg[0]["uuid"] == "uuid-X"
                assert embeddings_arg[0]["embedding"] == test_embedding
                assert embeddings_arg[0]["model"] == "test-model"
                found = True
                break
        assert found, "No batch_upsert_embeddings call found for Entity collection"

    # -- Parallel context search + batch hydration tests --

    def test_context_search_uses_batch_hydration(self):
        """Context phase must call get_nodes_batch instead of per-match get_node."""
        from sophia.ingestion.proposal_processor import ProposalProcessor

        mock_hcg = MagicMock()
        mock_hcg.get_nodes_batch.return_value = [
            {"uuid": "uuid-1", "name": "Alpha", "type": "entity", "properties": {}},
            {"uuid": "uuid-2", "name": "Beta", "type": "concept", "properties": {}},
        ]
        mock_milvus = MagicMock()
        mock_milvus.search_similar.return_value = [
            {"uuid": "uuid-1", "score": 0.1},
            {"uuid": "uuid-2", "score": 0.2},
        ]

        processor = ProposalProcessor(hcg_client=mock_hcg, milvus_sync=mock_milvus)
        result = processor.process(
            {
                "proposal_id": "p-batch-hydrate",
                "proposed_nodes": [],
                "document_embedding": {
                    "embedding": [0.5] * 384,
                    "embedding_id": "doc-1",
                    "dimension": 384,
                    "model": "all-MiniLM-L6-v2",
                },
                "raw_text": "test",
                "source_service": "hermes",
                "confidence": 0.7,
                "metadata": {},
            }
        )

        # get_nodes_batch should have been called (not individual get_node calls
        # for context hydration)
        mock_hcg.get_nodes_batch.assert_called_once()
        # The batch call should include all unique match uuids
        call_args = mock_hcg.get_nodes_batch.call_args[0][0]
        assert "uuid-1" in call_args
        assert "uuid-2" in call_args
        # Both nodes should appear in context
        ctx_uuids = {c["node_uuid"] for c in result["relevant_context"]}
        assert "uuid-1" in ctx_uuids
        assert "uuid-2" in ctx_uuids

    def test_context_search_parallel(self):
        """All 4 searchable collections must be searched and all results appear."""
        from sophia.ingestion.proposal_processor import (
            ProposalProcessor,
            SEARCHABLE_COLLECTIONS,
        )

        mock_hcg = MagicMock()
        # Each collection returns 1 unique match
        nodes = [
            {
                "uuid": f"uuid-{i}",
                "name": f"Node{i}",
                "type": coll.lower(),
                "properties": {},
            }
            for i, coll in enumerate(SEARCHABLE_COLLECTIONS)
        ]
        mock_hcg.get_nodes_batch.return_value = nodes

        mock_milvus = MagicMock()
        # Each collection search returns 1 match with a unique uuid
        mock_milvus.search_similar.side_effect = [
            [{"uuid": f"uuid-{i}", "score": 0.1 * (i + 1)}]
            for i in range(len(SEARCHABLE_COLLECTIONS))
        ]

        processor = ProposalProcessor(hcg_client=mock_hcg, milvus_sync=mock_milvus)
        result = processor.process(
            {
                "proposal_id": "p-parallel",
                "proposed_nodes": [],
                "document_embedding": {
                    "embedding": [0.5] * 384,
                    "embedding_id": "doc-1",
                    "dimension": 384,
                    "model": "all-MiniLM-L6-v2",
                },
                "raw_text": "test parallel",
                "source_service": "hermes",
                "confidence": 0.7,
                "metadata": {},
            }
        )

        # All 4 collections should have been searched
        assert mock_milvus.search_similar.call_count == len(SEARCHABLE_COLLECTIONS)
        # All 4 results should appear in context
        ctx_uuids = {c["node_uuid"] for c in result["relevant_context"]}
        for i in range(len(SEARCHABLE_COLLECTIONS)):
            assert (
                f"uuid-{i}" in ctx_uuids
            ), f"uuid-{i} missing from context: {ctx_uuids}"

    def test_context_search_handles_collection_failure(self):
        """If one collection search raises, others still return results."""
        from sophia.ingestion.proposal_processor import ProposalProcessor

        mock_hcg = MagicMock()
        mock_hcg.get_nodes_batch.return_value = [
            {"uuid": "uuid-ok", "name": "OkNode", "type": "concept", "properties": {}},
        ]

        mock_milvus = MagicMock()
        # Entity search raises, Concept returns a match, State/Process return empty
        mock_milvus.search_similar.side_effect = [
            RuntimeError("Milvus timeout"),  # Entity fails
            [{"uuid": "uuid-ok", "score": 0.1}],  # Concept succeeds
            [],  # State empty
            [],  # Process empty
        ]

        processor = ProposalProcessor(hcg_client=mock_hcg, milvus_sync=mock_milvus)
        result = processor.process(
            {
                "proposal_id": "p-fail-one",
                "proposed_nodes": [],
                "document_embedding": {
                    "embedding": [0.5] * 384,
                    "embedding_id": "doc-1",
                    "dimension": 384,
                    "model": "all-MiniLM-L6-v2",
                },
                "raw_text": "test failure",
                "source_service": "hermes",
                "confidence": 0.7,
                "metadata": {},
            }
        )

        # Despite Entity collection failure, Concept result should appear
        assert len(result["relevant_context"]) == 1
        assert result["relevant_context"][0]["node_uuid"] == "uuid-ok"

    def test_context_search_empty_matches(self):
        """When no matches are found, get_nodes_batch should not be called."""
        from sophia.ingestion.proposal_processor import ProposalProcessor

        mock_hcg = MagicMock()
        mock_milvus = MagicMock()
        mock_milvus.search_similar.return_value = []  # no matches in any collection

        processor = ProposalProcessor(hcg_client=mock_hcg, milvus_sync=mock_milvus)
        result = processor.process(
            {
                "proposal_id": "p-empty",
                "proposed_nodes": [],
                "document_embedding": {
                    "embedding": [0.5] * 384,
                    "embedding_id": "doc-1",
                    "dimension": 384,
                    "model": "all-MiniLM-L6-v2",
                },
                "raw_text": "test empty",
                "source_service": "hermes",
                "confidence": 0.7,
                "metadata": {},
            }
        )

        # No matches -> get_nodes_batch should not be called
        mock_hcg.get_nodes_batch.assert_not_called()
        assert result["relevant_context"] == []


class TestProposalProcessorEventBus:
    def test_proposal_processor_accepts_event_bus(self):
        """ProposalProcessor accepts optional event_bus parameter."""
        from sophia.ingestion.proposal_processor import ProposalProcessor

        mock_hcg = MagicMock()
        mock_milvus = MagicMock()
        mock_event_bus = MagicMock()
        processor = ProposalProcessor(mock_hcg, mock_milvus, event_bus=mock_event_bus)
        assert processor._event_bus is mock_event_bus

    def test_proposal_processor_event_bus_defaults_to_none(self):
        """ProposalProcessor works without event_bus."""
        from sophia.ingestion.proposal_processor import ProposalProcessor

        mock_hcg = MagicMock()
        mock_milvus = MagicMock()
        processor = ProposalProcessor(mock_hcg, mock_milvus)
        assert processor._event_bus is None

    def test_process_publishes_batch_event(self):
        """process() publishes a proposal_processed event via EventBus."""
        from sophia.ingestion.proposal_processor import ProposalProcessor

        mock_hcg = MagicMock()
        mock_milvus = MagicMock()
        mock_event_bus = MagicMock()

        # Configure mocks to let process() run through node creation path
        mock_hcg.add_node.return_value = "node-uuid-1"
        mock_hcg.add_edge.return_value = "edge-uuid-1"
        mock_hcg.get_node.return_value = {
            "uuid": "type_entity",
            "name": "entity",
            "properties": {"member_count": 1, "centroid": [0.1] * 384},
        }
        mock_hcg.get_nodes_batch.return_value = []
        mock_hcg.find_nodes_by_names.return_value = {}
        mock_milvus.search_similar.return_value = []
        mock_milvus.find_nearest_types.return_value = [
            {"uuid": "type_entity", "score": 0.1},
        ]
        mock_milvus.batch_upsert_embeddings.return_value = None

        processor = ProposalProcessor(mock_hcg, mock_milvus, event_bus=mock_event_bus)

        proposal = {
            "proposal_id": "p-event-test",
            "proposed_nodes": [
                {
                    "name": "Alice",
                    "type": "entity",
                    "embedding": [0.1] * 384,
                    "model": "all-MiniLM-L6-v2",
                    "properties": {},
                }
            ],
            "proposed_edges": [],
            "document_embedding": {
                "embedding": [0.5] * 384,
                "embedding_id": "doc-1",
                "dimension": 384,
                "model": "all-MiniLM-L6-v2",
            },
            "raw_text": "test event publishing",
            "source_service": "hermes",
            "confidence": 0.7,
            "metadata": {},
        }

        processor.process(proposal)

        mock_event_bus.publish.assert_called_once()
        channel, event = mock_event_bus.publish.call_args[0]
        assert channel == "logos:sophia:proposal_processed"
        assert event["event_type"] == "proposal_processed"
        assert event["source"] == "sophia"
        assert "payload" in event
        payload = event["payload"]
        assert "affected_node_uuids" in payload
        assert "stored_node_ids" in payload
        assert "stored_edge_ids" in payload
        assert "new_types" in payload
        assert "updated_types" in payload
        assert "node-uuid-1" in payload["stored_node_ids"]

    def test_process_no_event_bus_no_publish(self):
        """process() works without event_bus -- no publish call."""
        from sophia.ingestion.proposal_processor import ProposalProcessor

        mock_hcg = MagicMock()
        mock_milvus = MagicMock()

        mock_hcg.add_node.return_value = "node-uuid-1"
        mock_hcg.get_nodes_batch.return_value = []
        mock_milvus.search_similar.return_value = []
        mock_milvus.find_nearest_types.return_value = [
            {"uuid": "type_entity", "score": 0.1},
        ]

        processor = ProposalProcessor(mock_hcg, mock_milvus)

        proposal = {
            "proposal_id": "p-no-bus",
            "proposed_nodes": [
                {
                    "name": "Bob",
                    "type": "entity",
                    "embedding": [0.2] * 384,
                    "model": "all-MiniLM-L6-v2",
                    "properties": {},
                }
            ],
            "proposed_edges": [],
            "document_embedding": {},
            "raw_text": "test no event bus",
            "source_service": "hermes",
            "confidence": 0.7,
        }

        # Should not raise even without event_bus
        result = processor.process(proposal)
        assert "stored_node_ids" in result

    def test_process_publish_failure_does_not_break_processing(self):
        """If EventBus.publish() raises, process() still returns normally."""
        from sophia.ingestion.proposal_processor import ProposalProcessor

        mock_hcg = MagicMock()
        mock_milvus = MagicMock()
        mock_event_bus = MagicMock()
        mock_event_bus.publish.side_effect = RuntimeError("Redis down")

        mock_hcg.add_node.return_value = "node-uuid-1"
        mock_hcg.get_nodes_batch.return_value = []
        mock_milvus.search_similar.return_value = []
        mock_milvus.find_nearest_types.return_value = [
            {"uuid": "type_entity", "score": 0.1},
        ]

        processor = ProposalProcessor(mock_hcg, mock_milvus, event_bus=mock_event_bus)

        proposal = {
            "proposal_id": "p-fail-bus",
            "proposed_nodes": [
                {
                    "name": "Charlie",
                    "type": "entity",
                    "embedding": [0.3] * 384,
                    "model": "all-MiniLM-L6-v2",
                    "properties": {},
                }
            ],
            "proposed_edges": [],
            "document_embedding": {},
            "raw_text": "test publish failure",
            "source_service": "hermes",
            "confidence": 0.7,
        }

        result = processor.process(proposal)
        assert "stored_node_ids" in result
        assert "node-uuid-1" in result["stored_node_ids"]
        mock_event_bus.publish.assert_called_once()


class TestProposalProcessorRedisSnapshot:
    def _make_processor_with_redis(
        self, mock_hcg=None, mock_milvus=None, mock_event_bus=None, mock_redis=None
    ):
        """Helper to create a processor with Redis and sensible mock defaults."""
        from sophia.ingestion.proposal_processor import ProposalProcessor

        if mock_hcg is None:
            mock_hcg = MagicMock()
        if mock_milvus is None:
            mock_milvus = MagicMock()
        if mock_event_bus is None:
            mock_event_bus = MagicMock()
        if mock_redis is None:
            mock_redis = MagicMock()

        mock_hcg.get_relation_vocabulary.return_value = {}
        mock_hcg.add_node.return_value = "new-uuid"
        mock_hcg.add_edge.return_value = "edge-uuid"
        mock_hcg.get_node.return_value = {
            "uuid": "type_entity",
            "name": "entity",
            "properties": {"member_count": 1, "centroid": [0.1] * 384},
        }
        mock_hcg.get_nodes_batch.return_value = []
        mock_hcg.find_nodes_by_names.return_value = {}
        mock_milvus.search_similar.return_value = []
        mock_milvus.find_nearest_types.return_value = [
            {"uuid": "type_entity", "score": 0.1},
        ]
        mock_milvus.batch_upsert_embeddings.return_value = None

        processor = ProposalProcessor(
            mock_hcg, mock_milvus, event_bus=mock_event_bus, redis_client=mock_redis
        )
        return processor, mock_hcg, mock_milvus, mock_event_bus, mock_redis

    def _make_proposal(self, nodes=None, edges=None):
        """Helper to create a minimal proposal."""
        return {
            "proposal_id": "p-redis-test",
            "proposed_nodes": nodes
            or [
                {
                    "name": "TestNode",
                    "type": "entity",
                    "embedding": [0.1] * 384,
                    "model": "all-MiniLM-L6-v2",
                    "properties": {},
                }
            ],
            "proposed_edges": edges or [],
            "document_embedding": {},
            "raw_text": "redis test",
            "source_service": "hermes",
            "confidence": 0.7,
        }

    def test_graph_catalogs_written_before_notification(self):
        import json

        processor, graph, _, bus, redis = self._make_processor_with_redis()
        graph.get_all_type_definitions.return_value = [
            {"name": "planet", "uuid": "t", "properties": {"member_count": 8}}
        ]
        graph.get_relation_vocabulary.return_value = {"LARGEST_IN": {"edge_count": 2}}
        redis.set.reset_mock()
        redis.publish.reset_mock()

        def check_snapshot(channel, event):
            assert channel == "logos:sophia:proposal_processed"
            snapshots = {
                k: json.loads(raw)
                for k, raw in (c.args for c in redis.set.call_args_list)
            }
            assert snapshots["logos:ontology:types"]["planet"]["member_count"] == 8
            assert snapshots["logos:ontology:relations"] == {
                "LARGEST_IN": {"edge_count": 2}
            }

        bus.publish.side_effect = check_snapshot
        processor._publish_batch_event(["n"], ["e"], [], [], ["n"], strict=True)
        bus.publish.assert_called_once()
        redis.publish.assert_not_called()

    def test_process_writes_type_snapshot_to_redis(self):
        """process() writes full type list to Redis key logos:ontology:types."""
        import json

        processor, mock_hcg, _, _, mock_redis = self._make_processor_with_redis()

        # Set up the get_all_type_definitions return for type snapshot
        mock_hcg.get_all_type_definitions.return_value = [
            {
                "uuid": "type_entity",
                "name": "entity",
                "properties": {"member_count": 5},
            },
            {
                "uuid": "type_concept",
                "name": "concept",
                "properties": {"member_count": 3},
            },
        ]

        # Realm membership changes at ingest, even without minting a type.
        mock_redis.set.reset_mock()
        processor.process(self._make_proposal())

        # Verify Redis write
        mock_redis.set.assert_called_once()
        key = mock_redis.set.call_args[0][0]
        assert key == "logos:ontology:types"
        value = json.loads(mock_redis.set.call_args[0][1])
        assert isinstance(value, dict)
        assert "entity" in value
        assert value["entity"]["uuid"] == "type_entity"
        assert value["entity"]["member_count"] == 5
        assert "concept" in value
        assert value["concept"]["uuid"] == "type_concept"
        assert value["concept"]["member_count"] == 3

    def test_process_no_redis_client_skips_snapshot(self):
        """process() skips type snapshot when redis_client is None."""
        from sophia.ingestion.proposal_processor import ProposalProcessor

        mock_hcg = MagicMock()
        mock_milvus = MagicMock()
        mock_hcg.add_node.return_value = "new-uuid"
        mock_hcg.get_nodes_batch.return_value = []
        mock_milvus.search_similar.return_value = []
        mock_milvus.find_nearest_types.return_value = [
            {"uuid": "type_entity", "score": 0.1},
        ]

        processor = ProposalProcessor(mock_hcg, mock_milvus)

        # Should not raise even without redis_client
        result = processor.process(self._make_proposal())
        assert "stored_node_ids" in result
        # With the positional model, get_all_type_definitions is called during
        # ingest to build the realm-root catalog (uuid_by_name) regardless of
        # whether redis is configured -- it is NOT a snapshot-only call. The
        # snapshot write is skipped because publish_type_snapshot short-circuits
        # when redis is None. Verify processing succeeded without raising.
        assert isinstance(result["stored_node_ids"], list)

    def test_process_redis_write_failure_does_not_break_processing(self):
        """If the Redis snapshot write fails, neither construction nor
        process() breaks.

        Both boot snapshots and the subsequent proposal refresh hit this failure.
        """
        mock_hcg = MagicMock()
        mock_hcg.get_all_type_definitions.return_value = [
            {
                "uuid": "type_entity",
                "name": "entity",
                "properties": {"member_count": 1},
            },
        ]
        mock_redis = MagicMock()
        mock_hcg.get_relation_vocabulary.return_value = {}
        mock_redis.set.side_effect = RuntimeError("Redis connection lost")

        # Construction publishes the snapshot and must swallow the failure.
        processor, _, _, _, _ = self._make_processor_with_redis(
            mock_hcg=mock_hcg, mock_redis=mock_redis
        )
        assert mock_redis.set.call_count == 2

        result = processor.process(self._make_proposal())
        assert "stored_node_ids" in result
        assert "new-uuid" in result["stored_node_ids"]

    def test_process_hcg_query_failure_does_not_break_processing(self):
        """If HCG type query fails, process() still returns results."""
        processor, mock_hcg, _, _, mock_redis = self._make_processor_with_redis()

        mock_hcg.get_all_type_definitions.side_effect = RuntimeError("Neo4j down")
        # Construction already published once before the failure was wired
        # (sophia#195) — reset so the assertion covers only process().
        mock_redis.set.reset_mock()

        result = processor.process(self._make_proposal())
        assert "stored_node_ids" in result
        assert "new-uuid" in result["stored_node_ids"]
        # Redis should not have been written to
        mock_redis.set.assert_not_called()

    def test_type_snapshot_skips_nameless_records(self):
        """Type records with empty names are excluded from the snapshot."""
        import json

        processor, mock_hcg, _, _, mock_redis = self._make_processor_with_redis()

        mock_hcg.get_all_type_definitions.return_value = [
            {
                "uuid": "type_entity",
                "name": "entity",
                "properties": {"member_count": 2},
            },
            {"uuid": "type_empty", "name": "", "properties": {"member_count": 0}},
        ]

        processor._write_type_snapshot()

        value = json.loads(mock_redis.set.call_args[0][1])
        assert "entity" in value
        assert "" not in value
        assert len(value) == 1


class TestRealmTriage:
    """#505: ingest collapses the hermes NER ontology type to a realm and parks
    the new instance under its realm root via an IS_A edge (membership = edge).
    """

    def test_realm_for_maps_ontology_types(self):
        from sophia.ingestion.proposal_processor import _realm_for

        for t in ["entity", "location", "object", "agent", "workspace", "zone"]:
            assert _realm_for(t) == "entity", t
        for t in ["process", "action"]:
            assert _realm_for(t) == "process", t
        for t in ["concept", "state", "data", "goal", "plan", "capability"]:
            assert _realm_for(t) == "concept", t

    def test_realm_for_is_case_insensitive(self):
        from sophia.ingestion.proposal_processor import _realm_for

        assert _realm_for("LOCATION") == "entity"
        assert _realm_for("Action") == "process"

    def test_realm_for_unknown_defaults_to_entity(self):
        from sophia.ingestion.proposal_processor import _realm_for

        assert _realm_for("GPE") == "entity"
        assert _realm_for("") == "entity"
        assert _realm_for(None) == "entity"

    def test_realm_for_non_string_defaults_to_entity(self):
        """A malformed payload (non-string ontology type) must not raise."""
        from sophia.ingestion.proposal_processor import _realm_for

        assert _realm_for(5) == "entity"  # type: ignore[arg-type]
        assert _realm_for({"x": 1}) == "entity"  # type: ignore[arg-type]
        assert _realm_for(["entity"]) == "entity"  # type: ignore[arg-type]

    def test_collection_for_is_single_content_collection(self):
        from sophia.ingestion.proposal_processor import _collection_for

        for nt in ["entity", "concept", "process", "object", "anything"]:
            assert _collection_for(nt) == "Entity", nt

    def test_ingest_parks_instance_under_realm_root_via_is_a_edge(self):
        """A proposed concept-realm node is created with node_type=concept and an
        IS_A edge to the concept realm root: no type_uuid property is stamped, the
        classifier is never consulted, and the embedding lands in the one content
        collection.
        """
        from sophia.ingestion.proposal_processor import ProposalProcessor

        mock_hcg = MagicMock()
        mock_hcg.add_node.return_value = "node-1"
        # Realm roots are resolved BY NODE NAME (find_nodes_by_names), not the
        # member-gated type catalog -- so a childless realm still resolves and the
        # IS_A edge is written in the same breath as the `type` stamp.
        mock_hcg.find_nodes_by_names.return_value = {
            "entity": {"name": "entity", "uuid": "realm-entity"},
            "concept": {"name": "concept", "uuid": "realm-concept"},
            "process": {"name": "process", "uuid": "realm-process"},
        }
        # placement._walk_to_realm calls get_node to confirm a node is a realm root.
        _realm_nodes = {
            "realm-entity": {"name": "entity", "uuid": "realm-entity"},
            "realm-concept": {"name": "concept", "uuid": "realm-concept"},
            "realm-process": {"name": "process", "uuid": "realm-process"},
        }
        mock_hcg.get_node.side_effect = lambda uuid: _realm_nodes.get(uuid, {})
        mock_hcg.query_edges_from.return_value = []
        mock_hcg.add_edge.return_value = "edge-1"

        mock_milvus = MagicMock()
        mock_milvus.search_similar.return_value = []

        processor = ProposalProcessor(hcg_client=mock_hcg, milvus_sync=mock_milvus)
        processor.process(
            {
                "proposal_id": "p1",
                "proposed_nodes": [
                    {
                        "name": "Democracy",
                        "type": "concept",
                        "embedding": [0.1] * 384,
                        "model": "all-MiniLM-L6-v2",
                        "properties": {},
                    }
                ],
                "proposed_edges": [],
                "document_embedding": {},
                "raw_text": "Democracy",
                "source_service": "hermes",
                "confidence": 0.7,
            }
        )

        add_node_kwargs = mock_hcg.add_node.call_args.kwargs
        assert add_node_kwargs["node_type"] == "concept"
        assert "type_uuid" not in add_node_kwargs["properties"]
        assert add_node_kwargs["properties"]["hermes_type_hint"] == "concept"

        is_a_calls = [
            c for c in mock_hcg.add_edge.call_args_list if c.args[2:3] == ("IS_A",)
        ]
        assert is_a_calls, "expected an instance->realm IS_A edge"
        assert is_a_calls[0].args[0] == "node-1"
        assert is_a_calls[0].args[1] == "realm-concept"

        mock_milvus.find_nearest_types.assert_not_called()

        batch_calls = mock_milvus.batch_upsert_embeddings.call_args_list
        assert batch_calls
        assert batch_calls[0].kwargs.get("node_type") == "Entity"
        assert batch_calls[0].kwargs["embeddings"][0]["uuid"] == "node-1"

    def test_cold_start_parks_via_name_when_realm_has_no_members(self):
        """Regression: on a cold graph the realm roots have no members, so the
        positional type catalog (get_all_type_definitions) omits them. Parking
        must still resolve the realm BY NAME and write the instance->realm IS_A
        edge -- not strand the node unparked while its `type` stamp lands.
        """
        from sophia.ingestion.proposal_processor import ProposalProcessor

        mock_hcg = MagicMock()
        mock_hcg.add_node.return_value = "n1"
        # Childless realms -> the positional catalog is empty...
        mock_hcg.get_all_type_definitions.return_value = []
        # ...but the realm roots still exist as nodes and resolve by name.
        mock_hcg.find_nodes_by_names.return_value = {
            "entity": {"name": "entity", "uuid": "realm-entity"},
            "concept": {"name": "concept", "uuid": "realm-concept"},
            "process": {"name": "process", "uuid": "realm-process"},
        }
        mock_hcg.get_node.side_effect = lambda uuid: {
            "realm-entity": {"name": "entity", "uuid": "realm-entity"},
        }.get(uuid, {})
        mock_hcg.query_edges_from.return_value = []
        mock_hcg.add_edge.return_value = "e1"

        mock_milvus = MagicMock()
        mock_milvus.search_similar.return_value = []

        processor = ProposalProcessor(hcg_client=mock_hcg, milvus_sync=mock_milvus)
        processor.process(
            {
                "proposal_id": "p1",
                "proposed_nodes": [
                    {
                        "name": "narwhal",
                        "type": "entity",
                        "embedding": [0.1] * 384,
                        "model": "all-MiniLM-L6-v2",
                        "properties": {},
                    }
                ],
                "proposed_edges": [],
                "document_embedding": {},
                "raw_text": "narwhal",
                "source_service": "hermes",
                "confidence": 0.7,
            }
        )

        is_a = [c for c in mock_hcg.add_edge.call_args_list if c.args[2:3] == ("IS_A",)]
        assert is_a, "instance must be parked under its realm even with empty catalog"
        assert is_a[0].args[0] == "n1"
        assert is_a[0].args[1] == "realm-entity"


class TestSnapshotPublishOnInit:
    def test_init_publishes_type_snapshot(self):
        """Constructing the processor publishes the type snapshot (sophia#195).

        Ingest stopped minting types in #505, so the `if new_types or
        updated_types` per-batch gate never fires in production — without an
        init-time publish, logos:ontology:types never exists after a
        wipe+reseed and hermes's TypeRegistry stays empty.
        """
        import json

        from sophia.ingestion.proposal_processor import ProposalProcessor

        mock_hcg = MagicMock()
        mock_hcg.get_all_type_definitions.return_value = [
            {
                "uuid": "type_entity",
                "name": "entity",
                "properties": {"member_count": 5},
            },
        ]
        mock_redis = MagicMock()
        mock_hcg.get_relation_vocabulary.return_value = {}

        ProposalProcessor(
            hcg_client=mock_hcg,
            milvus_sync=MagicMock(),
            event_bus=MagicMock(),
            redis_client=mock_redis,
        )

        snapshots = {
            call.args[0]: json.loads(call.args[1])
            for call in mock_redis.set.call_args_list
        }
        assert snapshots["logos:ontology:types"]["entity"]["uuid"] == "type_entity"
        assert snapshots["logos:ontology:relations"] == {}

    def test_init_without_redis_does_not_publish_or_raise(self):
        from sophia.ingestion.proposal_processor import ProposalProcessor

        ProposalProcessor(
            hcg_client=MagicMock(),
            milvus_sync=MagicMock(),
            event_bus=None,
            redis_client=None,
        )


def test_reply_state_is_explicit_scoped_and_independent_of_embedding_search():
    from sophia.ingestion.proposal_processor import ProposalProcessor

    graph = MagicMock()
    processor = ProposalProcessor(hcg_client=graph, milvus_sync=MagicMock())
    props = {
        "private": "unrelated",
        "reply_state": {
            "conversation_id": "a",
            "content": {"active": "Why did the block slip?"},
        },
    }
    graph.get_node.return_value = {
        "uuid": "current_state",
        "type": "state",
        "properties": props,
    }

    def returned(**meta):
        return processor.process(
            {
                "proposal_id": "s",
                "metadata": meta,
                "proposed_nodes": [],
                "proposed_edges": [],
            }
        )["relevant_context"]

    assert returned(conversation_id="a") == []
    graph.get_node.assert_not_called()
    assert returned(conversation_id="b", sophia_voice=True) == []
    (item,) = returned(conversation_id="a", sophia_voice=True)
    assert item == {
        "kind": "sophia_state",
        "as_of": item["as_of"],
        "content": props["reply_state"]["content"],
    }
    graph.get_node.assert_called_with("current_state")
    entry = processor._context_entry(
        graph.get_node.return_value, {"uuid": "current_state", "score": 1}
    )
    assert "reply_state" not in entry["properties"]
    graph.get_node.return_value = {"type": "state", "properties": None}
    assert returned(conversation_id="a", sophia_voice=True) == []
    graph.get_node.side_effect = RuntimeError("unavailable")
    assert returned(conversation_id="a", sophia_voice=True) == []
