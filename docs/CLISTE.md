# Sophia's Cliste dependency

Sophia uses the installed `cliste-core` library behind its private cognition
imports. Python 3.12, PyTorch and NumPy are normal runtime dependencies.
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

The normal installation downloads the public [Cliste core 0.2.0 wheel](https://github.com/c-daly/cliste-poibli/releases/tag/v0.2.0)
and resolves [Foundry v0.7.5](https://github.com/c-daly/logos/releases/tag/v0.7.5)
from its Git release tag. Poetry's lock records the core wheel checksum and the
resolved Foundry source commit. The Docker base is pinned to the corresponding
verified image digest and the shared CI workflows use that same Foundry revision.
An optional historical checkpoint can be supplied through
`SOPHIA_COMPATIBILITY_HISTORY` for the previous-history compatibility check.

The shared development Neo4j service uses ports 7474 and 7687. The generated
Sophia test stack uses host ports 47474 and 47687 by default so that tests
can use a dedicated database alongside the development service. Set
`SOPHIA_TEST_NEO4J_HTTP_PORT` and `SOPHIA_TEST_NEO4J_BOLT_PORT` to choose other
host ports. Neo4j still listens on 7474 and 7687 inside the container. The
test runners discover the actual Compose mappings.

The adapter uses the existing `Memory`, `byte_equal`, and `content_digest`
implementations. Sophia's current service starts through its existing API
entry point. This dependency work qualifies memory serialization and library
compatibility; continuing service-owned memory and graph/recall invocations
are integration work tracked separately.
