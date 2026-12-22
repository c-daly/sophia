#!/bin/bash
# Start test services (Neo4j + Milvus) for integration/e2e testing

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
COMPOSE_FILE="${REPO_ROOT}/containers/docker-compose.test.yml"
COMPOSE_SOPHIA="${REPO_ROOT}/containers/docker-compose.test.sophia.yml"

# shellcheck source=scripts/test_stack_env.sh
source "${SCRIPT_DIR}/test_stack_env.sh"

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

compose() {
    docker compose -f "${COMPOSE_FILE}" -f "${COMPOSE_SOPHIA}" "$@"
}

sophia_local_test_auth

# Start OTel observability stack if available
OTEL_COMPOSE="${REPO_ROOT}/../logos/infra/docker-compose.otel.yml"
if [ -f "${OTEL_COMPOSE}" ]; then
    echo -e "${BLUE}Starting OTel observability stack...${NC}"
    docker compose -f "${OTEL_COMPOSE}" up -d 2>/dev/null &&         echo -e "${GREEN}✓ OTel stack started (Collector, Tempo, Grafana)${NC}" ||         echo -e "${YELLOW}⚠ OTel stack failed to start (traces will not be collected)${NC}"
fi

echo -e "${BLUE}Starting Sophia test services...${NC}"
compose up -d --wait --wait-timeout 240
sophia_test_ports

echo -e "${GREEN}Services are ready!${NC}"
echo ""
echo "Port Configuration:"
echo "  Neo4j:  bolt://localhost:${NEO4J_BOLT_PORT} (http: ${NEO4J_HTTP_PORT})"
echo "  Milvus: localhost:${MILVUS_PORT} (health: ${MILVUS_METRICS_PORT})"
echo ""
echo "Run tests with:"
echo "  ./scripts/test_integration.sh"
echo "  ./scripts/test_e2e.sh"
echo "  ./scripts/test_all.sh"
echo ""
echo "Stop services with:"
echo "  ./scripts/stop_services.sh"
