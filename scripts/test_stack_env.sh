#!/usr/bin/env bash
# Shared by the test runners and CI. Sourcing this file needs no Docker daemon.

sophia_local_test_auth() {
    # Local runners start Compose with the credential from Foundry's test env.
    if [[ -z "${NEO4J_PASSWORD:-}" ]]; then
        local root
        root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || return 1
        NEO4J_PASSWORD=$(cd "$root" && poetry run python -c \
            'from sophia.env import load_stack_env; print(load_stack_env()["NEO4J_PASSWORD"])') || return 1
        export NEO4J_PASSWORD
    fi
    export NEO4J_USER="${NEO4J_USER:-neo4j}"
    export SOPHIA_API_TOKEN="${SOPHIA_API_TOKEN:-test-token-for-sophia}"
}

sophia_test_port() {
    local directory endpoint
    directory="$(cd "$(dirname "${BASH_SOURCE[0]}")/../containers" && pwd)" || return 1
    endpoint=$(docker compose -f "$directory/docker-compose.test.yml" \
        -f "$directory/docker-compose.test.sophia.yml" port "$1" "$2") || return 1
    if [[ "$endpoint" == *$'\n'* || ! "$endpoint" =~ ^.+:[0-9]+$ ]]; then
        printf 'Invalid published port for %s:%s\n' "$1" "$2" >&2
        return 1
    fi
    local port="${endpoint##*:}"
    if [[ ${#port} -gt 5 ]] || (( 10#$port < 1 || 10#$port > 65535 )); then
        printf 'Invalid published port for %s:%s\n' "$1" "$2" >&2
        return 1
    fi
    printf '%s\n' "$port"
}

sophia_test_ports() {
    # Only the target ports are fixed. Preserve explicit local overrides.
    NEO4J_HTTP_PORT=${NEO4J_HTTP_PORT:-$(sophia_test_port neo4j 7474)} || return 1
    NEO4J_BOLT_PORT=${NEO4J_BOLT_PORT:-$(sophia_test_port neo4j 7687)} || return 1
    MILVUS_PORT=${MILVUS_PORT:-$(sophia_test_port milvus 19530)} || return 1
    MILVUS_METRICS_PORT=${MILVUS_METRICS_PORT:-$(sophia_test_port milvus 9091)} || return 1
    REDIS_PORT=${REDIS_PORT:-$(sophia_test_port redis 6379)} || return 1
    SOPHIA_PORT=${SOPHIA_PORT:-$(sophia_test_port sophia 8000)} || return 1
    export NEO4J_HTTP_PORT NEO4J_BOLT_PORT MILVUS_PORT MILVUS_METRICS_PORT REDIS_PORT SOPHIA_PORT
    export NEO4J_HOST="${NEO4J_HOST:-localhost}"
    export NEO4J_URI="${NEO4J_URI:-bolt://$NEO4J_HOST:$NEO4J_BOLT_PORT}"
    export MILVUS_HOST="${MILVUS_HOST:-localhost}"
    export MILVUS_HEALTHCHECK="${MILVUS_HEALTHCHECK:-http://$MILVUS_HOST:$MILVUS_METRICS_PORT/healthz}"
    export REDIS_HOST="${REDIS_HOST:-localhost}"
    export REDIS_URL="${REDIS_URL:-redis://$REDIS_HOST:$REDIS_PORT/0}"
    export SOPHIA_TEST_REDIS_URL="${SOPHIA_TEST_REDIS_URL:-redis://$REDIS_HOST:$REDIS_PORT/15}"
    export SOPHIA_URL="${SOPHIA_URL:-http://localhost:$SOPHIA_PORT}"
}

sophia_experience_test_target() {
    # Mark the actual Compose database through its container, then connect to
    # its discovered published port. Inherited development URIs are irrelevant.
    local directory port redis_port marker
    directory="$(cd "$(dirname "${BASH_SOURCE[0]}")/../containers" && pwd)" || return 1
    local -a compose_args=(-f "$directory/docker-compose.test.yml" -f "$directory/docker-compose.test.sophia.yml")
    port=$(sophia_test_port neo4j 7687) || return 1
    redis_port=$(sophia_test_port redis 6379) || return 1
    marker=$(docker compose "${compose_args[@]}" ps -q neo4j) || return 1
    [[ "$marker" =~ ^[a-f0-9]{12,64}$ ]] || return 1
    docker compose "${compose_args[@]}" exec -T neo4j cypher-shell \
        -u "$NEO4J_USER" -p "$NEO4J_PASSWORD" \
        "MERGE (:SophiaExperienceTestMarker {id:'$marker'}) MERGE (:SophiaDeliveryTestMarker {id:'$marker'})" >/dev/null || return 1
    # Queue tests use their own Redis database, independent of the live worker
    # (DB 0) and maintenance integration cases (DB 15).
    docker compose "${compose_args[@]}" exec -T redis redis-cli -n 14 \
        SET logos:delivery-test-marker "$marker" >/dev/null || return 1
    export SOPHIA_EXPERIENCE_TEST_URI="bolt://127.0.0.1:$port"
    export SOPHIA_EXPERIENCE_TEST_USER="$NEO4J_USER"
    export SOPHIA_EXPERIENCE_TEST_PASSWORD="$NEO4J_PASSWORD"
    export SOPHIA_EXPERIENCE_TEST_MARKER="$marker"
    export SOPHIA_DELIVERY_TEST_NEO4J_URI="$SOPHIA_EXPERIENCE_TEST_URI"
    export SOPHIA_DELIVERY_TEST_NEO4J_USER="$NEO4J_USER"
    export SOPHIA_DELIVERY_TEST_NEO4J_PASSWORD="$NEO4J_PASSWORD"
    export SOPHIA_DELIVERY_TEST_REDIS_URI="redis://127.0.0.1:$redis_port/14"
    export SOPHIA_DELIVERY_TEST_MARKER="$marker"
}
