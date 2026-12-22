"""The local test runner resolves the ports of its own Compose project."""

import os
from pathlib import Path
import subprocess

import pytest

pytestmark = pytest.mark.unit
SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "test_stack_env.sh"


def _run_shell(body: str, **overrides: str) -> subprocess.CompletedProcess[str]:
    variables = {
        "NEO4J_HTTP_PORT",
        "NEO4J_BOLT_PORT",
        "NEO4J_HOST",
        "MILVUS_PORT",
        "MILVUS_METRICS_PORT",
        "REDIS_PORT",
        "SOPHIA_PORT",
        "NEO4J_URI",
        "MILVUS_HOST",
        "MILVUS_HEALTHCHECK",
        "REDIS_HOST",
        "REDIS_URL",
        "SOPHIA_TEST_REDIS_URL",
        "SOPHIA_URL",
    }
    env = {key: value for key, value in os.environ.items() if key not in variables}
    env.update(overrides)
    return subprocess.run(
        ["bash", "-c", f'source "$1"\n{body}', "stack-env-test", str(SCRIPT)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_discovered_ports_are_used_for_all_services() -> None:
    result = _run_shell(
        """
docker() {
    case "${*: -2}" in
        'neo4j 7474') printf '127.0.0.1:54741\\n';;
        'neo4j 7687') printf '127.0.0.1:54742\\n';;
        'milvus 19530') printf '127.0.0.1:54743\\n';;
        'milvus 9091') printf '127.0.0.1:54744\\n';;
        'redis 6379') printf '127.0.0.1:54745\\n';;
        'sophia 8000') printf '127.0.0.1:54700\\n';;
        *) return 1;;
    esac
}
sophia_test_ports || exit 1
printf '%s\\n' "$NEO4J_URI" "$MILVUS_PORT" "$MILVUS_HEALTHCHECK" \
    "$REDIS_URL" "$SOPHIA_TEST_REDIS_URL" "$SOPHIA_URL"
"""
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "bolt://localhost:54742",
        "54743",
        "http://localhost:54744/healthz",
        "redis://localhost:54745/0",
        "redis://localhost:54745/15",
        "http://localhost:54700",
    ]


def test_explicit_port_overrides_are_preserved() -> None:
    result = _run_shell(
        """
docker() { return 1; }
sophia_test_ports || exit 1
printf '%s\\n' "$REDIS_URL" "$SOPHIA_URL"
""",
        NEO4J_HTTP_PORT="54741",
        NEO4J_BOLT_PORT="54742",
        MILVUS_PORT="54743",
        MILVUS_METRICS_PORT="54744",
        REDIS_PORT="54745",
        SOPHIA_PORT="54700",
        REDIS_URL="redis://127.0.0.1:54745/4",
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "redis://127.0.0.1:54745/4",
        "http://localhost:54700",
    ]


def test_experience_tests_mark_the_compose_database_and_use_its_actual_port() -> None:
    result = _run_shell(
        """
docker() {
    case "$*" in
        *' port neo4j 7687') printf '127.0.0.1:54742\\n';;
        *' port redis 6379') printf '127.0.0.1:54745\\n';;
        *' ps -q neo4j') printf 'abcdef123456\\n';;
        *' exec -T neo4j cypher-shell '*"MERGE (:SophiaExperienceTestMarker {id:'abcdef123456'}) MERGE (:SophiaDeliveryTestMarker {id:'abcdef123456'})") return 0;;
        *' exec -T redis redis-cli -n 14 SET logos:delivery-test-marker abcdef123456') return 0;;
        *) return 1;;
    esac
}
sophia_experience_test_target || exit 1
printf '%s\\n' "$SOPHIA_EXPERIENCE_TEST_URI" "$SOPHIA_EXPERIENCE_TEST_MARKER" \
    "$SOPHIA_DELIVERY_TEST_NEO4J_URI" "$SOPHIA_DELIVERY_TEST_REDIS_URI" "$SOPHIA_DELIVERY_TEST_MARKER"
""",
        NEO4J_URI="bolt://localhost:7687",
        NEO4J_USER="neo4j",
        NEO4J_PASSWORD="test-password",
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "bolt://127.0.0.1:54742",
        "abcdef123456",
        "bolt://127.0.0.1:54742",
        "redis://127.0.0.1:54745/14",
        "abcdef123456",
    ]


@pytest.mark.parametrize("endpoint", ["not-a-port", "127.0.0.1:65536", "host:0"])
def test_invalid_published_port_fails(endpoint: str) -> None:
    result = _run_shell(
        'docker() { printf "%s\\n" "$TEST_ENDPOINT"; }\nsophia_test_ports',
        TEST_ENDPOINT=endpoint,
    )
    assert result.returncode != 0


def test_unavailable_compose_project_fails() -> None:
    result = _run_shell("docker() { return 1; }\nsophia_test_ports")
    assert result.returncode != 0
