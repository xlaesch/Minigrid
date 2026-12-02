from __future__ import annotations

import json
import threading

import pytest

from minigrid.mazes import suite
from minigrid.mazes.suite import SUITE, Job, Result, Suite, check_suite, plan

MODELS = [("claude", "a"), ("claude", "b"), ("codex", "c")]


def fake_player(fail: set[str] = frozenset(), calls: list | None = None):
    lock = threading.Lock()

    def player(job: Job, runs, logs) -> Result:
        with lock:
            if calls is not None:
                calls.append(job)
        if job.key in fail:
            return Result(job, False, "tool_protocol_error", "boom")
        return Result(job, True, "goal", attempts=10, efficiency=1.0)

    return player


def test_every_suite_seed_holds_its_constraints():
    assert check_suite() == []


def test_passes_split_the_three_seeds():
    first, second = plan(MODELS, 1), plan(MODELS, 2)
    for model in MODELS:
        assert [(j.maze.name, j.seed) for j in first[model]] == [
            (m.name, s) for m in SUITE for s in m.seeds[:2]
        ]
        assert [j.seed for j in second[model]] == [m.seeds[2] for m in SUITE]


def test_command_passes_size_seed_and_constraints(tmp_path):
    maze = next(m for m in SUITE if m.name == "3d-ice30-doors")
    command = Job("claude", "opus", maze, 2, 1).command(tmp_path, tmp_path / "o.jsonl")
    joined = " ".join(command)
    assert "--maze 3d --size 4 --seed 2" in joined
    assert "--constraint ice=30,doors_keys" in joined and "--headless" in joined


def test_both_passes_run_when_nothing_fails(tmp_path):
    calls: list[Job] = []
    runner = Suite(tmp_path, None, fake_player(calls=calls), echo=lambda _: None, stagger=0)
    assert runner.run_pass(1, MODELS, resume=False) == []
    assert runner.run_pass(2, MODELS, resume=False) == []
    assert len(calls) == len(MODELS) * len(SUITE) * 3
    lines = (tmp_path / "suite" / "log.jsonl").read_text().splitlines()
    assert len(lines) == len(calls) and all(json.loads(l)["ok"] for l in lines)


def test_a_failure_stops_only_that_model_and_main_skips_pass_two(tmp_path, monkeypatch):
    bad = plan(MODELS, 1)[MODELS[0]][3]
    calls: list[Job] = []
    player = fake_player({bad.key}, calls)
    monkeypatch.setattr(
        suite, "Suite", lambda runs, per_client: Suite(runs, per_client, player, echo=lambda _: None, stagger=0)
    )
    monkeypatch.setattr(suite, "write_index", lambda root: root / "index.csv")
    args = ["--runs", str(tmp_path)] + sum((["--model", f"{c}:{m}"] for c, m in MODELS), [])
    assert suite.main(args) == 1
    assert all(job.stage == 1 for job in calls)
    per_model = {m: sum(1 for j in calls if (j.client, j.model) == m) for m in MODELS}
    assert per_model[MODELS[0]] == 4  # stopped after the failed run
    assert per_model[MODELS[1]] == per_model[MODELS[2]] == len(SUITE) * 2


def test_resume_skips_runs_that_already_ended_in_the_maze(tmp_path):
    bad = plan(MODELS, 1)[MODELS[0]][3]
    Suite(tmp_path, None, fake_player({bad.key}), echo=lambda _: None, stagger=0).run_pass(
        1, MODELS, resume=False
    )
    calls: list[Job] = []
    again = Suite(tmp_path, None, fake_player(calls=calls), echo=lambda _: None, stagger=0)
    assert again.run_pass(1, MODELS, resume=True) == []
    assert [j.key for j in calls] == [j.key for j in plan(MODELS, 1)[MODELS[0]][3:]]


def test_per_client_limit_caps_concurrent_runs(tmp_path):
    running = {"claude": 0}
    peak = {"claude": 0}
    lock = threading.Lock()
    gate = threading.Event()

    def player(job, runs, logs):
        with lock:
            running[job.client] = running.get(job.client, 0) + 1
            peak[job.client] = max(peak.get(job.client, 0), running[job.client])
        gate.wait(0.05)
        with lock:
            running[job.client] -= 1
        return Result(job, True, "goal")

    models = [("claude", "a"), ("claude", "b"), ("claude", "c")]
    Suite(tmp_path, 2, player, echo=lambda _: None, stagger=0).run_pass(2, models, resume=False)
    assert peak["claude"] <= 2


@pytest.mark.parametrize("text", ["opus", "openai:x", "claude:"])
def test_bad_model_spec_is_rejected(text):
    with pytest.raises(Exception):
        suite.parse_model(text)
