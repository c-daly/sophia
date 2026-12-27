"""Check the core boundary and the reviewed checkpoint formats."""

import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from cliste.core import Memory, tensors
from sophia.cognition.learner import Learner
from sophia.cognition.tensors import byte_equal, content_digest
from tests.unit.cognition.memory_compatibility import identity

pytestmark = pytest.mark.unit


def test_sophia_uses_the_library() -> None:
    assert Learner is Memory
    assert byte_equal is tensors.byte_equal
    assert content_digest is tensors.content_digest


def test_continue_previous_history(tmp_path: Path) -> None:
    history = os.environ.get("SOPHIA_COMPATIBILITY_HISTORY")
    if history is None:
        pytest.skip("historical checkpoint required for continuation qualification")
    fixture = Path(history).resolve()

    probe = Path(__file__).with_name("memory_compatibility.py")
    prior = tmp_path / "prior-written.pt"
    current = tmp_path / "current-written.pt"
    for command in (
        ["prior", str(fixture), str(prior)],
        ["current", str(prior), str(current)],
        ["verify", str(current)],
    ):
        subprocess.run(
            [sys.executable, str(probe), *command],
            cwd=tmp_path,
            check=True,
            timeout=90,
        )


def test_extended_clock_survives_checkpoint(tmp_path: Path) -> None:
    memory = Learner()
    cue = torch.ones(2048, dtype=torch.complex64)
    whole = memory.observe(cue)
    memory.context.tick(4)
    checkpoint = tmp_path / "extended.pt"
    memory.save(checkpoint)
    assert torch.load(checkpoint, weights_only=True)["schema"] == 2

    restored = Learner.load(checkpoint)
    assert identity(restored) == identity(memory)
    assert byte_equal(restored.parts(whole), cue[None])
    tick = memory.future(1)
    restored.observe(-cue)
    assert byte_equal(restored.times[-1], tick)


def test_unsupported_checkpoint_format(tmp_path: Path) -> None:
    memory = Learner()
    memory.observe(torch.ones(2048, dtype=torch.complex64))
    valid = tmp_path / "valid.pt"
    invalid = tmp_path / "unsupported.pt"
    memory.save(valid)
    state = torch.load(valid, weights_only=True)
    state["schema"] = 999
    torch.save(state, invalid)
    with pytest.raises(ValueError, match="checkpoint"):
        Learner.load(invalid)
