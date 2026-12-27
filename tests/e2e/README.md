# End-to-End Tests

This directory contains Sophia's end-to-end (e2e) integration tests.

## Stack Configuration

The test stack is configured via compose files at the repository root:
- `containers/docker-compose.test.yml` - Base infrastructure (Neo4j, Milvus)
- `containers/docker-compose.test.sophia.yml` - Sophia API service overlay

The default Compose project is now `sophia-test`. If upgrading a local test
stack that used the implicit `containers` project, inspect
`docker compose -p containers -f containers/docker-compose.test.yml -f containers/docker-compose.test.sophia.yml ps -a`.
If the listed services belong to the old Sophia test stack, use the same command
with `down` in place of `ps -a` before starting the renamed project. Previously
selected explicit project names and port overrides are still supported.

### Services

Sophia requires:
- **Neo4j** (ports 7474/7687 by default) - Knowledge graph storage
- **Milvus** (ports 47530/47091) - Vector similarity search
- **Sophia API** (port 47000) - The service under test

### Port Allocation

Sophia uses the 47xxx port range to avoid conflicts:
| Service | Host Port | Container Port |
|---------|-----------|----------------|
| Neo4j HTTP | 7474 | 7474 |
| Neo4j Bolt | 7687 | 7687 |
| Milvus gRPC | 47530 | 19530 |
| Milvus Health | 47091 | 9091 |

## Running Integration Tests

### Using the Helper Scripts

```bash
# Start the test stack
./scripts/start_services.sh

# Run integration tests
./scripts/test_integration.sh test

# Run e2e tests
./scripts/test_e2e.sh

# Stop the stack
./scripts/stop_services.sh
```

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `SOPHIA_API_TOKEN` | API authentication token | `test-token-for-sophia` |
| `NEO4J_URI` | Neo4j connection URI | `bolt://localhost:47687` |
| `NEO4J_USER` | Neo4j username | `neo4j` |
| `NEO4J_PASSWORD` | Neo4j password | `neo4jtest` |
| `MILVUS_HOST` | Milvus host | `localhost` |
| `MILVUS_PORT` | Milvus port | `47530` |
| `SOPHIA_URL` | Sophia API URL | `http://localhost:47000` |

## Running Locally

```bash
# Start all services
docker compose -f containers/docker-compose.test.yml -f containers/docker-compose.test.sophia.yml up -d

# Run tests
poetry run pytest tests/ -v

# Stop services
docker compose -f containers/docker-compose.test.yml -f containers/docker-compose.test.sophia.yml down
```
