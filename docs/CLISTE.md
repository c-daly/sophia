# Sophia's Cliste dependency

Sophia uses the installed `cliste-core` and `cliste-codecs` libraries behind its
internal cognition interface. Cliste uses PyTorch and NumPy for vector and memory
operations. The ordinary installation and CI use the locked CPU tensor wheels.
The optional `ml` group adds CPU Torchvision for model-backed development tests;
the `otel` extra enables the SDK and OTLP exporter.

```bash
poetry env use python3.12
poetry check --lock --strict
poetry install --sync -E otel
poetry run python -m pip check
poetry run python -c 'from sophia.cognition.learner import Learner; from cliste.core import Memory; assert Learner is Memory'
```

## Qualify a local action critic

The experimental planning branch uses `cliste.core.credit`. Build matching
wheels from the private Cliste critic branch in an isolated checkout with
Python 3.12. Install them into a fresh target and run Sophia against that
target from the Sophia checkout.

```bash
candidate=$(mktemp -d)
(cd "$CLISTE_SOURCE" && poetry run python libraries/build.py -o "$candidate/dist")
poetry run python -m pip install --no-deps --no-index --target "$candidate/site" "$candidate"/dist/*.whl
PYTHONPATH="$candidate/site:src" poetry run python -m pytest tests/unit/cognition/test_goal*.py
```

Set `CLISTE_SOURCE` to the private source checkout containing the critic.
The current public 0.3.0 wheel predates this capability. A reviewed release
and a dependency lock update are required for a standalone deployment.

## Container installation

The GPU-capable ML deployment has its own dependency lock in `deployment/ml`.
It resolves Sophia's package and the same Cliste and Foundry releases with CUDA
Torch and Torchvision. Build that image with `SOPHIA_INSTALL_ML=1` or use a
separate Poetry environment from `deployment/ml`. Pull request builds qualify
the ordinary container. The ML container qualification is available through
manual workflow dispatch.

The normal installation downloads the public [Cliste core and codecs 0.3.0 wheels](https://github.com/c-daly/cliste-poibli/releases/tag/v0.3.0)
and resolves [Foundry v0.7.7](https://github.com/c-daly/logos/releases/tag/v0.7.7)
from its Git release tag. Poetry's lock records both wheel checksums and the
resolved Foundry source commit (`da8e181ed`). The Docker base pins the
corresponding image digest. The shared CI and publishing workflows have their
own Foundry pin at `5ec785a47` (v0.7.5).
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
