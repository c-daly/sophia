"""Exercise the internal learner with ordinary states, without sensors or services."""

from pathlib import Path

import pytest
import torch

from sophia.cognition.learner import Learner
from sophia.cognition.tensors import byte_equal, content_digest

pytestmark = pytest.mark.unit


def states(count: int) -> torch.Tensor:
    rng = torch.Generator().manual_seed(5821)
    phase = torch.rand(count, 2048, generator=rng) * (2 * torch.pi)
    return torch.polar(torch.ones_like(phase), phase)


def identities(rows: torch.Tensor) -> list[str]:
    return sorted(map(content_digest, rows))


def test_width_and_checkpoint_integrity(tmp_path: Path) -> None:
    memory = Learner()
    with pytest.raises(ValueError, match="2048"):
        Learner(1024)
    with pytest.raises(ValueError, match="2048"):
        memory.observe(torch.ones(4096, dtype=torch.complex64))
    assert not len(memory)
    memory.observe(states(2))
    path = tmp_path / "memory"
    memory.save(path)
    with pytest.raises(FileExistsError):
        memory.save(path)
    payload = torch.load(path, weights_only=True)
    payload["state"]["vectors"][0, 0] = 0
    torch.save(payload, path)
    with pytest.raises(ValueError, match="checkpoint"):
        Learner.load(path)


@pytest.mark.parametrize("reverse", [False, True])
def test_shared_parts_stay_independent_and_context_narrows_recall(
    reverse: bool,
) -> None:
    memory = Learner()
    song, room, street, missing = states(4)
    first, second = (street, room) if reverse else (room, street)
    a = memory.observe(torch.stack([first, song, song]))
    b = memory.observe(torch.stack([song, second]))
    assert not byte_equal(a, b)
    assert byte_equal(memory.parts(a), torch.stack([first, song, song]))
    assert byte_equal(memory.recall(song), song[None])
    broad, specific, absent = memory.lookup(
        [song, torch.stack([song, room] if reverse else [room, song]), missing]
    )
    assert identities(broad) == identities([a, b])
    assert byte_equal(specific, (b if reverse else a)[None])
    assert len(absent) == 0
    broad.zero_()
    assert identities(memory.recall(song, experiences=True)) == identities([a, b])


def test_question_and_later_evidence_are_separate() -> None:
    memory = Learner()
    item, attribute, answer, other = states(4)
    cues = torch.stack([item, attribute])
    question, empty = memory.ask(cues)
    assert len(empty) == 0
    assert byte_equal(memory.lookup([cues])[0], question[None])
    assert not len(memory.lookup([answer])[0])
    evidence = memory.observe(torch.stack([answer, attribute, item]))
    distractor = memory.observe(torch.stack([item, other]))
    broad, specific = memory.lookup([item, cues])
    assert identities(broad) == identities([question, evidence, distractor])
    assert identities(specific) == identities([question, evidence])
    assert byte_equal(memory.parts(question), cues)
    assert byte_equal(memory.lookup([torch.vstack([answer, cues])])[0], evidence[None])


def test_follow_uses_the_supplied_context_before_recording() -> None:
    memory = Learner()
    a, b, c, d = states(4)
    first = memory.observe(torch.stack([a, b]))
    linked = memory.observe(torch.stack([b, c]))
    memory.observe(torch.stack([b, d]))
    questions = [a, torch.stack([a, c])]
    hits = memory.lookup(questions)
    assert byte_equal(hits[0], first[None]) and len(hits[1]) == 0
    follows, miss = memory.follow(hits, [c, c])
    assert byte_equal(follows, linked[None]) and len(miss) == 0
    asked, unanswered = memory.remember(questions, hits)
    assert len(memory.lookup([torch.stack([asked, first])])[0]) == 1
    assert len(memory.lookup([torch.stack([unanswered, first])])[0]) == 0


def test_goal_and_continuation_keep_membership_and_time(tmp_path: Path) -> None:
    memory = Learner(seed=917)
    place, song, need = states(3)
    wanted = memory.observe(torch.stack([place, song, song]), ticks=15)
    future = memory.future(21)
    goal = memory.goal(wanted, future, need)
    assert byte_equal(memory.parts(goal), torch.stack([wanted, future, need]))
    assert byte_equal(memory.times[-1], memory.times[-2])
    (inside,) = memory.nested(goal)
    assert byte_equal(inside, memory.parts(wanted))
    path = tmp_path / "checkpoint"
    memory.save(path)
    resumed = Learner.load(path)
    for life in (memory, resumed):
        assert (
            life.states.shape[1] == life.wholes.shape[1] == life.times.shape[1] == 2048
        )
        assert byte_equal(life.future(21), future)
        life.observe(torch.stack([goal, place, wanted, song, song]), ticks=21)
        assert byte_equal(life.times[-1], future)
    for field in ("states", "times", "wholes"):
        assert byte_equal(getattr(memory, field), getattr(resumed, field))
    for whole in memory.wholes:
        assert byte_equal(memory.parts(whole), resumed.parts(whole))
    assert identities(memory.lookup([song])[0]) == identities(resumed.lookup([song])[0])
