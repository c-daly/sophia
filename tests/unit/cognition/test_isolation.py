"""Guard the service boundary in a fresh process, independent of test order."""

import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.unit
def test_service_starts_without_loading_learner(tmp_path: Path) -> None:
    # The unit suite may already have imported the learner during collection.
    probe = """
import asyncio
import importlib
import sys
from unittest.mock import patch

import sophia
api = importlib.import_module("sophia.api.app")
app = api.create_app()

def assert_idle():
    assert not any(name.startswith("sophia.cognition") for name in sys.modules)
    assert "cliste.core" not in sys.modules
    assert "torch" not in sys.modules

async def start():
    assert_idle()
    with patch.object(api, "HCGClient", side_effect=ConnectionError("offline")) as client:
        async with app.router.lifespan_context(app):
            assert api._planner is not None
            assert_idle()
        assert client.call_args.kwargs["neo4j_uri"] == "bolt://127.0.0.1:54742"
    assert_idle()

asyncio.run(start())
import sophia.cognition
assert "sophia.cognition.learner" not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-B", "-c", probe],
        check=True,
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(sys.path),
            "NEO4J_PASSWORD": "offline",
            "NEO4J_URI": "bolt://127.0.0.1:54742",
            "NEO4J_HOST": "localhost",
            "NEO4J_BOLT_PORT": "7687",
            "SOPHIA_FEEDBACK_ENABLED": "false",
            "SOPHIA_MAINTENANCE_ENABLED": "false",
            "MEDIA_STORAGE_ROOT": str(tmp_path / "media"),
        },
        timeout=60,
    )
    assert not list(tmp_path.rglob("*.pt"))
