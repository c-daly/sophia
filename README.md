# Sophia

[![CI](https://github.com/c-daly/sophia/actions/workflows/ci.yml/badge.svg)](https://github.com/c-daly/sophia/actions/workflows/ci.yml)

**Non-linguistic cognitive core for [Project LOGOS](https://github.com/c-daly/logos)**

Sophia handles cognition without language: planning, execution, world models, and perception (JEPA). Hermes handles all linguistic I/O.

## Quick Start

```bash
# Install
poetry install

# Run tests
./scripts/test.sh

# Start dev server
./scripts/dev.sh

# Lint
./scripts/lint.sh
```

## API

Interactive docs at `http://localhost:47000/docs` when running.

See interactive docs for the full endpoint list.

## Architecture

Sophia provides:
- **Planner** - Backward-chaining goal decomposition
- **Executor** - Plan execution with state tracking
- **CWM** - Cognitive World Model (goals, actions, effects)
- **JEPA** - Visual perception via embeddings (not language)

Sophia is non-linguistic. For any text I/O, she relies on Hermes.

## Configuration

Uses `logos_config` for ports/settings. Sophia API runs on port 47000; infrastructure services are shared across all LOGOS repos.

| Service | Port |
|---------|------|
| API | 47000 |
| Neo4j HTTP | 7474 |
| Neo4j Bolt | 7687 |
| Milvus | 19530 |
| Redis | 6379 |

### Observability

The API initializes Foundry traces and metrics using the `OTEL_*` environment
settings. Host launches default to `http://localhost:4317` and service identity
`sophia`. Start the shared [logos-otel](https://github.com/c-daly/logos-otel)
deployment independently. For containers, set `OTEL_EXPORTER_OTLP_ENDPOINT` to
the collector's reachable gRPC address. Test containers disable telemetry by
default. To opt in, set `OTEL_SDK_DISABLED=false` and the collector endpoint.
An empty endpoint disables network export and `OTEL_SDK_DISABLED=true` disables
SDK initialization.

The proposal worker records delivery event and request identifiers, processing
duration, context publication, and associative-memory admission, recall and
decoding spans.

### Optional retrieval queries

Hermes can include a top-level `query` on a user proposal. The two forms are
`{"kind":"relation_lookup","anchor_name":"Noah","relation":"CALLED","direction":"incoming"}`
and `{"kind":"shared_mention","cue_names":["Noah","Iris"]}`. These requests
identify what to retrieve. Sophia resolves the mentions and selects evidence
from the directed graph lookup or the shared-mention result. A proposal with
a query cannot also assert edges or carry `metadata.language_intent`.

The proposal and its original observation must agree on text, event identity,
turn and conversation. If the observation arrives late, Sophia can resume
from the retained proposal and graph result. The decision is retained and
projected to Redis for that turn. Ordinary proposals keep the existing
processing path. `SOPHIA_LANGUAGE_DECISIONS_ENABLED` continues to govern
caller-supplied intent and follow-up communication.

### Conversation recovery

The Sophia writer admits conversation events in queue order. For graph
proposals it retains the receipt, then atomically transfers the original
Redis claim to a second FIFO. This preserves the embedding payload needed for
recovery. While graph processing retries, later observations and delivered
replies can enter the same continuing life. A transcript can therefore be
current while recall and conversation context still describe an earlier turn.

Monitor both pairs of Redis lists under `sophia:proposals:` —
`pending` and `processing` for intake, `graph:pending` and
`graph:processing` for proposals awaiting graph effects. Check `dead-letter`
for permanent rejections. Both consumers recover abandoned claims on startup.
Keep Redis and the original life together across restarts. Graph completion
reuses the original processing ID and publishes context under its original
conversation and generation.

Sophia [checks proposed identities](docs/CLISTE.md#recognition-before-graph-writes)
before attaching edges. Nearby embeddings supply candidates. Sophia asks
memory for help only when an earlier encounter with another identified
item could distinguish same-name candidates. A name mismatch keeps the
mentions separate. An edge stays unresolved if a proposed endpoint name
refers to several identities. The graph worker saves its decision
under the `recognition` step so that a retry cannot learn from its own writes.
This affects new decisions only. Existing edges and type placements are unchanged.

Before rolling back to a version that only reads the intake lists, pause
producers and let the current owner drain both pairs. Verify all four lengths
are zero. Older workers cannot discover the separate graph lists.

### Reading a transcript during a write

`GET /conversations/messages` verifies each retained utterance before returning
it. Keep the returned `life_id` and request the next page using `next_sequence`
as `after_sequence`. A short or empty page can still have `has_more=true`.
Advancing directly to `through_sequence` can skip messages.

When a live write or slow verification needs another poll, the endpoint
returns HTTP 503 with `Retry-After: 1`. Retry the same conversation, cursor
and limit after one second. Concurrent polls can share the outstanding read.
A 503 without the hint indicates unavailability. HTTP 409 means the cursor
belongs to another life and must be discarded.

## Development

See [AGENTS.md](AGENTS.md) for development guidelines.

```bash
# Lint
./scripts/lint.sh

# Type check
poetry run mypy src/

# All tests
./scripts/run_tests.sh all

# Unit / integration / e2e
./scripts/test_unit.sh
./scripts/test_integration.sh
./scripts/test_e2e.sh
```

## License

MIT
