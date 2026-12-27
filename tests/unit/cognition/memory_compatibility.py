"""Independent-process continuation probe for the reviewed memory fixture.

The fixture encoding is test-only. The probe queries the stored constituent
vectors directly through Memory and supplies no graph or source history to the
processes that reopen a checkpoint.
"""

from hashlib import sha256
from pathlib import Path
import sys

import torch

from sophia.cognition.learner import Learner
from sophia.cognition.tensors import byte_equal, content_digest

FIXTURE_SHA256 = "98b651c2fb712f8f8db7d81c922104784ef7115e11203dfa41593eabe4a61ccf"
INITIAL_IDENTITY = "4a6974e148d6988024aa364f0ee6b05a5c932408a01c23e3c2a5bf2ca6ac4aeb"
DIM = 2048


def _tag(role: str) -> torch.Tensor:
    seed = int.from_bytes(
        sha256(f"sophia:observed-relation:v1:{role}".encode()).digest()[:8],
        "little",
    )
    rng = torch.Generator().manual_seed(seed)
    phase = torch.rand(DIM, generator=rng) * (2 * torch.pi)
    return torch.polar(torch.ones_like(phase), phase)


def _value(role: str, value: int) -> torch.Tensor:
    bits = torch.tensor([1 if (value >> bit) & 1 else -1 for bit in range(128)])
    return _tag(role) * bits.repeat(DIM // 128)


def _observation(
    subject: int, target: int, episode: int, observed: int
) -> torch.Tensor:
    return torch.stack(
        [
            _value("subject", subject),
            _tag("relation:LOCATED_AT"),
            _value("object", target),
            _value("episode", episode),
            _value("observed", observed),
        ]
    )


def _expect(
    memory: Learner, subject: int, observations: tuple[tuple[int, int, int], ...]
) -> None:
    cues = torch.stack([_value("subject", subject), _tag("relation:LOCATED_AT")])
    answers = memory.recall(cues, experiences=True, minimum=1 - 1e-6)
    actual = {content_digest(memory.parts(whole)) for whole in answers}
    expected = {
        content_digest(_observation(subject, target, episode, observed))
        for target, episode, observed in observations
    }
    assert actual == expected


def identity(memory: Learner) -> str:
    return content_digest(
        [
            memory.states,
            memory.times,
            memory.wholes,
            [memory.parts(whole) for whole in memory.wholes],
            memory.future(21),
        ]
    )


def _append(memory: Learner, observation: torch.Tensor) -> None:
    tick = memory.future(1)
    previous = [(whole, memory.parts(whole)) for whole in memory.wholes]
    times = memory.times
    added = memory.observe(observation)
    assert byte_equal(memory.parts(added), observation)
    assert byte_equal(memory.times[-1], tick)
    assert byte_equal(memory.times[:-1], times)
    for whole, members in previous:
        assert byte_equal(memory.parts(whole), members)


def _save(memory: Learner, path: Path) -> None:
    memory.save(path)
    with path.with_suffix(".sha256").open("x") as manifest:
        manifest.write(identity(memory))


def _load(path: Path) -> Learner:
    memory = Learner.load(path)
    assert identity(memory) == path.with_suffix(".sha256").read_text()
    return memory


def prior(fixture: Path, destination: Path) -> None:
    assert sha256(fixture.read_bytes()).hexdigest() == FIXTURE_SHA256
    memory = Learner.load(fixture)
    assert identity(memory) == INITIAL_IDENTITY
    assert memory.dim == DIM and len(memory) == 5
    members = [memory.parts(whole) for whole in memory.wholes]
    assert byte_equal(members[-1][0], memory.wholes[-2])
    assert byte_equal(members[-2][1], members[-2][2])
    _expect(memory, 2, ((3, 12, 6),))
    _expect(memory, 4, ((5, 13, 7),))
    _expect(memory, 99, ())
    _append(memory, _observation(2, 5, 14, 8))
    _expect(memory, 2, ((3, 12, 6), (5, 14, 8)))
    _save(memory, destination)
    print(f"prior history: {identity(memory)}")


def current(source: Path, destination: Path) -> None:
    memory = _load(source)
    assert len(memory) == 6
    _expect(memory, 2, ((3, 12, 6), (5, 14, 8)))
    _expect(memory, 4, ((5, 13, 7),))
    _expect(memory, 99, ())
    _append(memory, _observation(99, 5, 15, 9))
    _save(memory, destination)
    print(f"continued history: {identity(memory)}")


def verify(source: Path) -> None:
    memory = _load(source)
    assert len(memory) == 7
    _expect(memory, 2, ((3, 12, 6), (5, 14, 8)))
    _expect(memory, 4, ((5, 13, 7),))
    _expect(memory, 99, ((5, 15, 9),))
    print("previous and new observations survived restart")


if __name__ == "__main__":
    phase = sys.argv[1]
    if phase == "prior":
        prior(Path(sys.argv[2]), Path(sys.argv[3]))
    elif phase == "current":
        current(Path(sys.argv[2]), Path(sys.argv[3]))
    elif phase == "verify":
        verify(Path(sys.argv[2]))
    else:
        raise SystemExit(f"unknown phase: {phase}")
