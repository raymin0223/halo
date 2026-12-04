"""Verify local round collection with deterministic fake actors and failed fixture futures."""

import json
import sys
from collections import Counter
from concurrent.futures import Future
from types import SimpleNamespace

import pytest

from competition.gemma12b.mixed_rl import online, oprd100, patches, tool_rollout
from competition.gemma12b.mixed_rl.pool import DOMAINS, draw
from competition.gemma12b.mixed_rl.routing import RouteLabels


@pytest.fixture
def local_round(monkeypatch):
    tasks = {f"{d}-{i}": {"id": f"{d}-{i}", "domain": d} for d in DOMAINS for i in range(2)}
    labels = RouteLabels.from_levels(tasks.values(), dict.fromkeys(tasks, "medium"))
    manifest = draw("release", list(tasks.values()), "policy", 0, each=2, generations=2, difficulty=labels)
    calls = []

    def sample(task, student, seed):
        calls.append((task["id"], seed))
        return {"patch": "test patch", "student_turns": [{"served_model": student[0]}]}

    def tool(task, student, seed, path):
        return sample(task, student, seed)

    def support(task, student, customer, seed, *, logprobs_mode):
        return sample(task, student, seed)

    prefix = "competition.gemma12b.mixed_rl."
    monkeypatch.setitem(sys.modules, prefix + "software_rollout", SimpleNamespace(run_software=tool))
    monkeypatch.setitem(sys.modules, prefix + "support", SimpleNamespace(run_support=support))
    monkeypatch.setattr(tool_rollout, "run_tool_domain", tool)
    monkeypatch.setattr(patches, "grade_patches", lambda _, batch: [0] * len(batch))
    students = {depth: (f"policy-p{depth}", "local") for depth in (1, 2, 3)}
    return manifest, tasks, calls, students


def failed_control():
    future = Future()
    future.set_exception(RuntimeError("fixture unavailable"))
    return future


def collect(folder, local_round, unavailable):
    manifest, tasks, _, student = local_round
    online.collect(
        folder,
        manifest,
        tasks,
        student,
        ("customer", "local"),
        {uid: failed_control() for uid in unavailable},
        workers=dict.fromkeys(DOMAINS, 1),
    )


def test_one_missing_fixture_preserves_graded_identity_for_every_attempt(tmp_path, local_round):
    manifest, _, calls, _ = local_round
    collect(tmp_path, local_round, {"software-0"})
    records = [json.loads(line) for line in (tmp_path / "receipts.jsonl").read_text().splitlines()]
    assert len(records) == len(manifest["groups"]) * 2
    expected = {(g["group"], d["index"]): (g, d) for g in manifest["groups"] for d in g["rollouts"]}
    for receipt in records:
        group, rollout = expected.pop((receipt["group"], receipt["index"]))
        assert receipt["id"] == group["id"] and receipt["loop_num_passes"] == group["loop_num_passes"]
        assert receipt["seed"] == rollout["seed"]
        assert all(receipt[k] == manifest[k] for k in ("policy", "release", "step"))
        assert ("infrastructure_error" in receipt) == (receipt["id"] == "software-0")
    assert not expected
    assert len(calls) == len(records) - 2


def test_all_software_down_blocks_round_and_resume_reuses_successes(tmp_path, local_round):
    manifest, _, calls, _ = local_round
    with pytest.raises(RuntimeError, match="No complete software group"):
        collect(tmp_path, local_round, {"software-0", "software-1"})
    assert not (tmp_path / "receipts.jsonl").exists()
    assert len(calls) == 12
    collect(tmp_path, local_round, set())
    assert Counter(calls) == Counter((g["id"], d["seed"]) for g in manifest["groups"] for d in g["rollouts"])
    # A resume also uses cached completed software episodes before consulting fixture readiness.
    collect(tmp_path, local_round, {"software-0", "software-1"})
    assert len(calls) == 16


def test_bound_native_control_exclusions_do_not_force_new_problem_draws(tmp_path, local_round, monkeypatch):
    def unscorable():
        future = Future()
        future.set_exception(online.FixtureUnscorable("Required test skipped on the reference patch"))
        return future

    monkeypatch.setattr(sys.modules[__name__], "failed_control", unscorable)
    collect(tmp_path, local_round, {"software-0", "software-1"})
    receipts = [json.loads(line) for line in (tmp_path / "receipts.jsonl").read_text().splitlines()]
    assert len(receipts) == 16
    assert sum("infrastructure_error" in row for row in receipts) == 4


def test_mismatched_seed_cannot_reuse_a_cached_receipt(tmp_path, local_round):
    manifest, tasks, calls, students = local_round
    group = next(g for g in manifest["groups"] if g["domain"] == "research")
    attempt = group["rollouts"][0]
    student = students[group["loop_num_passes"]]
    args = (tmp_path, manifest, group)
    online.collect_one(*args, attempt, tasks[group["id"]], student, ("customer", "local"))
    with pytest.raises(ValueError, match="another rollout"):
        online.collect_one(
            *args, {**attempt, "seed": attempt["seed"] + 1}, tasks[group["id"]], student, ("customer", "local")
        )
    assert calls == [(group["id"], attempt["seed"])]


def graded_issue(domain, status, error):
    return {"domain": domain, "status": status, "outcomes": [{"error": error}] if error else [{"raw": 0}]}


def test_common_grader_failure_blocks_updates_but_ties_and_fixture_failures_do_not():
    missing = graded_issue("app", "invalid_group", "ModuleNotFoundError: No module named 'fastapi'")
    tied = graded_issue("app", "uniform_reward", None)
    broken = graded_issue("app", "invalid_group", "ValueError: Missing required native evidence")
    other = graded_issue("software", "update", None)
    failed_fixture = graded_issue("app", "invalid_group", "upstream_infrastructure_error")
    with pytest.raises(oprd100.GraderUnavailable, match="app grader"):
        oprd100.ensure_grading_healthy({"groups": [missing, failed_fixture, missing, other]})
    for items in ([missing, tied], [missing, broken], [broken, broken], [tied, tied]):
        oprd100.ensure_grading_healthy({"groups": [*items, other]})


def test_cached_outage_is_archived_and_same_receipts_are_regraded(tmp_path, monkeypatch):
    run = tmp_path / "rounds/round-0"
    run.mkdir(parents=True)
    manifest = {"release": "release", "policy": "policy", "step": 0}
    (run / "round.json").write_text(json.dumps(manifest))
    receipts = run / "receipts.jsonl"
    receipts.write_text("frozen rollout bytes")
    grade = run / "graded.json"
    missing = graded_issue("app", "invalid_group", "RuntimeError: worker unavailable")
    grade.write_text(json.dumps({"groups": [missing, missing]}))
    args = SimpleNamespace(command="update", run_dir=tmp_path, round_index=0)
    commands = []
    monkeypatch.setattr(oprd100.subprocess, "run", lambda cmd, **kwargs: commands.append(cmd))
    with pytest.raises(oprd100.GraderUnavailable):
        oprd100.run(args)
    assert not grade.exists() and len(list(run.glob("graded.outage-*.json"))) == 1
    assert not commands and not (tmp_path / "checkpoints/pending.json").exists()

    # The controller regenerates the missing grade from the existing receipts on restart.
    def healthy_grader_or_update(cmd, **kwargs):
        commands.append(cmd)
        if cmd[2] == "competition.gemma12b.mixed_rl.rewards":
            grade.write_text(json.dumps({"groups": [graded_issue("app", "uniform_reward", None)]}))
        else:
            raise StopIteration("update invoked")

    monkeypatch.setattr(online, "catalog", lambda: ("release", []))
    monkeypatch.setattr(online.oprd100, "draw_next", lambda *_: None)
    monkeypatch.setattr(online.subprocess, "run", healthy_grader_or_update)
    with pytest.raises(StopIteration, match="update invoked"):
        online.train(tmp_path, 1)
    assert receipts.read_text() == "frozen rollout bytes"
    assert [cmd[2] for cmd in commands] == [
        "competition.gemma12b.mixed_rl.rewards",
        "competition.gemma12b.mixed_rl.oprd100",
    ]
