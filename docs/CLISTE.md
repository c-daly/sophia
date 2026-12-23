# Sophia's Cliste dependency

Sophia uses the installed `cliste-core` and `cliste-codecs` libraries behind its
private cognition imports. Python 3.12, PyTorch and NumPy are normal runtime dependencies.
The optional `ml` group adds Torchvision; the `otel` extra enables the SDK and
OTLP exporter. The normal runtime can perform CPU operations even when the
installed Linux PyTorch wheel also supports CUDA.

```bash
poetry env use python3.12
poetry check --lock --strict
poetry install --sync -E otel
poetry run python -m pip check
poetry run python -c 'from sophia.cognition.learner import Learner; from cliste.core import Memory; assert Learner is Memory'
```

The normal installation downloads the public [Cliste core and codecs 0.3.0 wheels](https://github.com/c-daly/cliste-poibli/releases/tag/v0.3.0)
and resolves [Foundry v0.7.5](https://github.com/c-daly/logos/releases/tag/v0.7.5)
from its Git release tag. Poetry's lock records both wheel checksums and the
resolved Foundry source commit. The Docker base is pinned to the corresponding
verified image digest and the shared CI workflows use that same Foundry revision.
An optional historical checkpoint can be supplied through
`SOPHIA_COMPATIBILITY_HISTORY` for the previous-history compatibility check.

The development Neo4j service and the generated Sophia test stack default
to ports 7474 and 7687. To run an isolated test stack alongside the
development service, set `SOPHIA_TEST_NEO4J_HTTP_PORT` and
`SOPHIA_TEST_NEO4J_BOLT_PORT` to unused host ports before starting Compose.
Set `SOPHIA_TEST_REDIS_PORT` to an unused port as well when Redis is running
locally. The test runners discover the published Compose mappings.

The adapter uses the existing `Memory`, `byte_equal`, `content_digest`,
`utf8_vectors`, and `read_utf8` implementations. When HCG storage is available,
Sophia restores one continuing experiential memory before starting its proposal
worker. The life belongs to the Sophia deployment and its Neo4j database.

| Environment variable | Default | Purpose |
| --- | --- | --- |
| `SOPHIA_MEMORY_LIFE_ID` | `sophia` | Stable identity of the continuing memory in the configured database |
| `SOPHIA_MEMORY_CHECKPOINT_INTERVAL` | `64` | Completed experiences between periodic snapshots |

Neo4j stores the permanent experience journal, exact encoded constituents,
admission receipts and Cliste checkpoints. A single renewable writer lease
protects the life from concurrent owners. A retry of an identical event returns
its existing receipt and a conflicting payload for that event is rejected.
On restart, the owner restores a checkpoint and replays the ordered remaining
journal. It validates reconstructed identities and experience times against the
durable receipts before serving requests. A graceful shutdown publishes a
checkpoint and releases the writer lease.

Checkpoint housekeeping retains the active verified snapshot and its previous
verified fallback. Damaged or rejected snapshots are quarantined for inspection.
The permanent journal and its admission receipts are retained in full.

Lease renewal continues independently during long history restores and other
memory operations. The `/health` response includes the `experiential_memory`
dependency so a failed restore or unavailable writer is visible to operators.

Admission and retrieval are available through Sophia's internal experience
coordinator. Delivery of all actual conversation events and reciprocal HCG
enrichment are the companion integration work.
