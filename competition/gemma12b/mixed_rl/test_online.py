"""Verify local round collection with deterministic fake actors and failed fixture futures."""

import json
import os
import socket
import subprocess
import sys
from collections import Counter
from concurrent.futures import CancelledError, Future
from contextlib import ExitStack, contextmanager, nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Condition, Event, Thread, Timer
from types import SimpleNamespace

import httpx
import pytest

from competition.gemma12b.agents.serving import ReplicaRoutes, route_students
from competition.gemma12b.mixed_rl import (
    math_science,
    online,
    oprd100,
    patches,
    rewards,
    software_batch,
    software_rollout,
    tool_rollout,
)
from competition.gemma12b.mixed_rl.pool import DOMAINS, MATH_SCIENCE_DOMAIN, NON_SWE_DOMAINS, draw
from competition.gemma12b.mixed_rl.research import CITATION_MODE
from competition.gemma12b.mixed_rl.routing import RouteLabels
from competition.gemma12b.mixed_rl.software_limits import PATCH_CPUS_ENV
from competition.gemma12b.mixed_rl.support_prompt import (
    SUPPORT_DOMAINS,
    SUPPORT_ROLE_GUIDANCE_VERSION,
    TELECOM_ROLE_GUIDANCE_V2,
    guidance_evidence,
)


@pytest.fixture
def local_round(monkeypatch):
    tasks = {f"{d}-{i}": {"id": f"{d}-{i}", "domain": d} for d in DOMAINS for i in range(2)}
    labels = RouteLabels.from_levels(tasks.values(), dict.fromkeys(tasks, "medium"))
    manifest = draw("release", list(tasks.values()), "policy", 0, each=2, generations=2, difficulty=labels)
    calls = []

    def sample(task, student, seed):
        calls.append((task["id"], seed))
        return {
            "patch": "test patch",
            "student_turns": [{"served_model": student[0]}],
            "assistant_output_tokens": [1],
        }

    def tool(task, student, seed, path):
        return sample(task, student, seed)

    def software(task, student, seed, path, *, guest=None):
        if guest is not None:
            guest.acquire(path)
        return sample(task, student, seed)

    @contextmanager
    def simulated_guest(uid, directory):
        yield f"socket-{uid}"

    def support(task, student, customer, seed, *, logprobs_mode, customer_max_tokens=None, support_role_guidance=False):
        return sample(task, student, seed) | guidance_evidence(support_role_guidance)

    prefix = "competition.gemma12b.mixed_rl."
    monkeypatch.setattr(software_rollout, "run_software", software)
    monkeypatch.setattr(software_rollout, "shared_guest", simulated_guest)
    monkeypatch.setitem(sys.modules, prefix + "support", SimpleNamespace(run_support=support))
    monkeypatch.setattr(tool_rollout, "run_tool_domain", tool)
    monkeypatch.setattr(patches, "grade_patches", lambda _, batch, **kwargs: [0] * len(batch))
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


def test_long_two_pass_rollouts_take_only_their_domain_and_depth_slots():
    def group(uid, domain, depth):
        return {
            "id": uid,
            "domain": domain,
            "loop_num_passes": depth,
            "rollouts": [{"index": i, "seed": f"{uid}-{i}"} for i in range(2)],
        }

    groups = [
        group("awm", "app", 2),
        group("one-pass", "app", 1),
        group("appworld", "app", 2),
        group("retail", "support", 2),
        group("airline-one-pass", "support", 1),
        group("tasksync", "app", 2),
        group("airline", "support", 2),
        group("research", "research", 2),
    ]
    manifest = {"groups": groups, "generations": 2}
    tasks = {uid: {"source": uid} for uid in ("awm", "appworld", "tasksync", "one-pass")}
    tasks.update(retail={"subdomain": "retail"}, airline={"subdomain": "airline"})
    order = online.build_rollout_order(manifest, tasks, prioritize_long_two_pass=True)
    assert [draw["seed"] for _, draw in order] == [
        "tasksync-0",
        "one-pass-0",
        "tasksync-1",
        "airline-0",
        "airline-one-pass-0",
        "appworld-0",
        "airline-1",
        "research-0",
        "appworld-1",
        "one-pass-1",
        "awm-0",
        "retail-0",
        "airline-one-pass-1",
        "awm-1",
        "retail-1",
        "research-1",
    ]
    assert online.build_rollout_order(manifest, tasks) == [
        (entry, entry["rollouts"][i]) for i in range(2) for entry in groups
    ]


@pytest.mark.parametrize("model_variant", oprd100.E4B_STUDENT_MODELS)
def test_e4b_training_uses_the_full_customer_output_budget(tmp_path, local_round, monkeypatch, model_variant):
    manifest, tasks, _, _ = local_round
    round_dir = tmp_path / "rounds" / "round-0"
    round_dir.mkdir(parents=True)
    (round_dir / "round.json").write_text(json.dumps(manifest))
    state = SimpleNamespace(update=0, next_round=0, student=tmp_path / "student")
    monkeypatch.setattr(online, "checkpoint_run", lambda *_: nullcontext(state))
    monkeypatch.setattr(online, "training_env", lambda: (None, {}))
    monkeypatch.setattr(online, "catalog", lambda key: (key, list(tasks.values())))
    monkeypatch.setattr(online, "prepare", lambda _: None)

    def check_draw(
        *args, student_model, problems_per_round, exclude_zero_of_eight, support_role_guidance, depth_counts=None
    ):
        assert student_model == model_variant
        assert problems_per_round == 16
        assert exclude_zero_of_eight
        assert support_role_guidance == dict.fromkeys(SUPPORT_DOMAINS, SUPPORT_ROLE_GUIDANCE_VERSION)
        assert depth_counts == ((0, 16, 0) if model_variant in oprd100.E4B_TWO_PASS_MODELS else None)

    monkeypatch.setattr(oprd100, "draw_next", check_draw)

    def check_budget(*args, customer_max_tokens):
        assert customer_max_tokens == 32_768
        raise CancelledError

    monkeypatch.setattr(online, "round_servers", check_budget)
    with pytest.raises(CancelledError):
        online.train(tmp_path, until=1, student_model=model_variant, problems_per_round=16, exclude_zero_of_eight=True)


@pytest.mark.parametrize("skip_intermediate_evals", [False, True])
@pytest.mark.parametrize(
    ("completed", "until", "student_model", "evaluation_panel", "depth_counts", "evaluation_depths"),
    [
        (41, 42, "e4b", "half", None, (1, 2, 3)),
        (100, 100, "e4b", "full", None, (1, 2, 3)),
        (20, 21, "e4b", "dev-v2.0", (0, 0, 32), (3,)),
        (20, 20, oprd100.E4B_INKLING_ARCH_V2_MODEL, "dev-v2.0", (16, 16, 0), (1, 2)),
        (20, 20, oprd100.E4B_INKLING_ARCH_V3_MODEL, "dev-v2.0", (12, 20, 0), (1, 2)),
    ],
)
def test_online_retries_due_evaluations_before_drawing_or_returning(
    tmp_path, monkeypatch, completed, until, student_model, evaluation_panel, depth_counts, evaluation_depths,
    skip_intermediate_evals,
):
    state = SimpleNamespace(update=completed, next_round=completed, student=tmp_path)
    monkeypatch.setattr(online, "checkpoint_run", lambda *_: nullcontext(state))
    monkeypatch.setattr(online, "training_env", lambda: (None, {}))
    attempts = []
    expected = [
        (tmp_path, step, {
            "student_model": student_model, "evaluation_panel": evaluation_panel, "evaluation_depths": evaluation_depths
        })
        for step in range(20, completed + 1, 20)
        if not skip_intermediate_evals or step == 100
    ]
    monkeypatch.setattr(oprd100, "evaluate_milestone", lambda path, step, **kw: attempts.append((path, step, kw)))

    def draw(*args, **kwargs):
        assert attempts == expected and completed < until
        raise CancelledError

    monkeypatch.setattr(oprd100, "draw_next", draw)
    options = {
        "until": until,
        "student_model": student_model,
        "evaluation_panel": evaluation_panel,
        "depth_counts": depth_counts,
        "skip_intermediate_evals": skip_intermediate_evals,
    }
    if completed < until:
        with pytest.raises(CancelledError):
            online.train(tmp_path, **options)
    else:
        online.train(tmp_path, **options)
    assert attempts == expected


def test_v6_shared_replay_keeps_checkpoint_recipe_and_round(tmp_path, monkeypatch):
    folder = tmp_path / "rounds/round-2"
    folder.mkdir(parents=True)
    (folder / "round.json").write_text("{}")
    for name in ("receipts.jsonl", "graded.json"):
        (folder / name).touch()
    recipes = []
    commands = []

    def checkpoint(run, base, recipe, **kwargs):
        recipes.append(recipe)
        return nullcontext(SimpleNamespace(update=2, next_round=2, student=tmp_path / "student"))

    def capture(args, **kwargs):
        commands.append(args)
        raise CancelledError

    monkeypatch.setattr(online, "checkpoint_run", checkpoint)
    monkeypatch.setattr(online, "training_env", lambda: (sys.executable, {}))
    monkeypatch.setattr(online.subprocess, "run", capture)
    monkeypatch.setattr(oprd100, "draw_next", lambda *_args, **_kwargs: None)
    for mode in ("off", "verify", "offload", "balanced"):
        with pytest.raises(CancelledError):
            online.train(
                tmp_path,
                50,
                no_swe=True,
                student_model=oprd100.E4B_INKLING_ARCH_V6_MODEL,
                depth_counts=(12, 20, 0),
                lr_warmup_updates=5,
                oprd_anneal_updates=30,
                update_trainer="halo",
                shared_replay=mode,
            )
    assert recipes[0] == recipes[1] == recipes[2] == recipes[3]
    assert commands[0][-2:] == ["update", "2"] and "--shared-replay" not in commands[0]
    assert commands[1] == [*commands[0], "--shared-replay", "verify"]
    assert commands[2] == [*commands[0], "--shared-replay", "offload"]
    assert commands[3] == [*commands[0], "--shared-replay", "balanced"]


@pytest.mark.parametrize("routing", ["default", "random", "difficulty"])
def test_no_swe_online_round_collects_only_four_domains_and_routes_the_updater(tmp_path, monkeypatch, routing):
    custom_schedule = routing != "default"
    rows = [{"id": f"{domain}-{i}", "domain": domain} for domain in NON_SWE_DOMAINS for i in range(8)]
    labels = RouteLabels.from_levels(rows, dict.fromkeys((r["id"] for r in rows), "medium"))
    manifest = draw("release", rows, "policy", 0, each=8, difficulty=labels, no_swe=True)
    folder = tmp_path / "rounds/round-0"
    folder.mkdir(parents=True)
    (folder / "round.json").write_text(json.dumps(manifest))
    state = SimpleNamespace(update=0, next_round=0, student=tmp_path / "student")
    monkeypatch.setattr(online, "checkpoint_run", lambda *_, **__: nullcontext(state))
    monkeypatch.setattr(online, "training_env", lambda: (sys.executable, {}))
    monkeypatch.setattr(online, "catalog", lambda key: (key, rows))
    monkeypatch.setattr(online, "bind_swe_grading", lambda *_: pytest.fail("Unexpected SWE resource binding"))
    monkeypatch.setattr(online, "prepare", lambda *_: pytest.fail("Unexpected SWE fixture preparation"))
    monkeypatch.setattr(online, "round_servers", lambda *_, **__: (None, None, None))

    def plan(*_, no_swe, **kwargs):
        assert no_swe and kwargs["student_model"] == "e4b-dory"
        assert kwargs.get("tasksync_min_one_from_round") == (19 if custom_schedule else None)
        assert kwargs.get("depth_counts") == ((12, 10, 10) if custom_schedule else None)
        assert kwargs.get("random_depth_routing", False) is (routing == "random")
        assert kwargs.get("depth_difficulty_weight") == (0.2 if routing == "difficulty" else None)

    def collect_round(output, _, tasks, student, customer, controls, *, workers, **kwargs):
        assert not controls
        assert workers == {"support": 24, "research": 16, "app": 24 if custom_schedule else 16, MATH_SCIENCE_DOMAIN: 24}
        assert kwargs["appworld_max_episode_output_tokens"] == (
            online.APPWORLD_MAX_EPISODE_OUTPUT_TOKENS if custom_schedule else None
        )
        assert kwargs["customer_max_tokens"] == (
            online.SUPPORT_CUSTOMER_MAX_OUTPUT_TOKENS if custom_schedule else 32_768
        )
        assert kwargs["telecom_role_guidance"] is not custom_schedule
        (output / "receipts.jsonl").touch()

    def subprocess_run(args, **kwargs):
        if args[2] == "competition.gemma12b.mixed_rl.rewards":
            assert Path(args[4]).is_file()
            return
        assert args[2] == "competition.gemma12b.mixed_rl.oprd100"
        assert "--no-swe" in args and "--last-pass-backprop" in args
        assert ("--random-depth-routing" in args) is (routing == "random")
        assert ("--depth-difficulty-weight" in args) is (routing == "difficulty")
        assert ("--skip-intermediate-evals" in args) is custom_schedule
        if routing == "difficulty":
            assert args[args.index("--depth-difficulty-weight") + 1] == "0.2"
        assert args[args.index("--evaluation-panel") + 1] == ("full" if custom_schedule else "half")
        if custom_schedule:
            depth = args.index("--depth-counts")
            assert args[depth + 1 : depth + 4] == ["12", "10", "10"]
            warmup = args.index("--lr-warmup-updates")
            assert args[warmup + 1] == "10"
            anneal = args.index("--oprd-anneal-updates")
            assert args[anneal + 1] == "50"
        else:
            assert not {"--depth-counts", "--lr-warmup-updates", "--oprd-anneal-updates"}.intersection(args)
        assert args[-2:] == ["update", "0"]
        raise StopIteration("update invoked")

    monkeypatch.setattr(oprd100, "draw_next", plan)
    monkeypatch.setattr(online, "collect", collect_round)
    monkeypatch.setattr(online.subprocess, "run", subprocess_run)
    overrides = (
        {
            "depth_counts": (12, 10, 10),
            "random_depth_routing": routing == "random",
            "depth_difficulty_weight": 0.2 if routing == "difficulty" else None,
            "tasksync_min_one_from_round": 19,
            "lr_warmup_updates": 10,
            "oprd_anneal_updates": 50,
            "evaluation_panel": "full",
            "skip_intermediate_evals": True,
            "app_rollout_workers": 24,
            "appworld_max_episode_output_tokens": online.APPWORLD_MAX_EPISODE_OUTPUT_TOKENS,
            "customer_max_tokens": online.SUPPORT_CUSTOMER_MAX_OUTPUT_TOKENS,
            "telecom_role_guidance": False,
        }
        if custom_schedule
        else {}
    )
    with pytest.raises(StopIteration, match="update invoked"):
        online.train(tmp_path, 1, student_model="e4b-dory", no_swe=True, last_pass_backprop=True, **overrides)


@pytest.mark.parametrize("source, default", [("appworld", 80_000), ("tasksync", 64_000)])
@pytest.mark.parametrize("cached", [False, True])
def test_app_output_budget_matches_saved_rollouts_on_resume(tmp_path, source, default, cached):
    group = {"group": "g", "id": "app", "rollouts": [{"index": 0}]}
    tasks = {"app": {"source": source}}
    path = tmp_path / "episodes/g/0.json"
    path.parent.mkdir(parents=True)
    setting = {"match": ("source", source), "field": "max_episode_output_tokens"}
    assert online.episode_setting_for_round(tmp_path, [group], tasks, default=default, **setting) == default
    evidence = {"max_episode_output_tokens": default} if cached else {}
    path.write_text(json.dumps({"evidence": evidence}))
    assert online.episode_setting_for_round(tmp_path, [group], tasks, default=90_000, **setting) == evidence.get(
        "max_episode_output_tokens"
    )


@pytest.mark.parametrize("failed", [False, True])
@pytest.mark.parametrize("guidance", [False, True, TELECOM_ROLE_GUIDANCE_V2])
def test_resuming_telecom_episodes_preserves_their_prompt_setting(tmp_path, failed, guidance):
    group = {"group": "g", "id": "support", "rollouts": [{"index": 0}]}
    tasks = {"support": {"subdomain": "telecom"}}
    setting = {
        "match": ("subdomain", "telecom"),
        "field": "telecom_role_guidance",
        "legacy": False,
        "include_errors": True,
    }
    path = tmp_path / ("episode-errors" if failed else "episodes") / "g/0.json"
    path.parent.mkdir(parents=True)
    assert online.episode_setting_for_round(
        tmp_path, [group], tasks, default=TELECOM_ROLE_GUIDANCE_V2, **setting
    ) == TELECOM_ROLE_GUIDANCE_V2
    evidence = {"telecom_role_guidance": guidance} if guidance else {}
    path.write_text(json.dumps(evidence if failed else {"evidence": evidence}))
    assert online.episode_setting_for_round(tmp_path, [group], tasks, default="future", **setting) == guidance


@pytest.mark.parametrize("domain", SUPPORT_DOMAINS)
@pytest.mark.parametrize("version", ["v4", SUPPORT_ROLE_GUIDANCE_VERSION])
def test_new_support_round_preserves_prompt_across_failed_draws(tmp_path, local_round, domain, version):
    manifest, tasks, _, _ = local_round
    task = tasks["support-0"]
    task["subdomain"] = domain
    manifest["support_role_guidance"] = dict.fromkeys(SUPPORT_DOMAINS, version)
    group = next(group for group in manifest["groups"] if group["id"] == task["id"])
    collect(tmp_path, local_round, {task["id"]})
    for rollout in group["rollouts"]:
        evidence = json.loads((tmp_path / "episode-errors" / group["group"] / f"{rollout['index']}.json").read_text())
        assert evidence["support_role_guidance"] == version
    collect(tmp_path, local_round, set())
    for rollout in group["rollouts"]:
        result = json.loads((tmp_path / "episodes" / group["group"] / f"{rollout['index']}.json").read_text())
        assert result["evidence"]["support_role_guidance"] == version


@pytest.mark.parametrize("evidence, limit", [({}, 32_768), ({"customer_max_tokens": 8_192}, 8_192)])
def test_support_resume_uses_the_customer_budget_of_saved_rollouts(tmp_path, evidence, limit):
    group = {"group": "g", "domain": "support", "rollouts": [{"index": 0}]}
    path = tmp_path / "episodes/g/0.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"evidence": evidence}))
    assert online.support_customer_limit_for_round(tmp_path, [group], 8_192, 32_768) == limit


@pytest.mark.parametrize("resume", [False, True])
def test_online_uses_one_citation_budget_per_round(tmp_path, local_round, monkeypatch, resume):
    manifest, tasks, _, _ = local_round
    group = next(g for g in manifest["groups"] if g["domain"] == "research")
    tasks[group["id"]]["metadata"] = {"reward_mode": CITATION_MODE}
    budgets = []
    sample = tool_rollout.run_tool_domain

    def tool(task, *args, **kwargs):
        evidence = sample(task, *args)
        if task["id"] == group["id"]:
            budgets.append(kwargs["citation_total_tokens"])
            if kwargs["citation_total_tokens"] is not None:
                evidence["citation_total_tokens"] = kwargs["citation_total_tokens"]
        return evidence

    monkeypatch.setattr(tool_rollout, "run_tool_domain", tool)
    if resume:
        student = local_round[3][group["loop_num_passes"]]
        online.collect_one(
            tmp_path,
            manifest,
            group,
            group["rollouts"][0],
            tasks[group["id"]],
            student,
            ("customer", "local"),
            citation_total_tokens=None,
        )
    collect(tmp_path, local_round, [])
    assert budgets == [None if resume else 200_000] * 2


@pytest.mark.parametrize("resume", [False, True])
def test_online_uses_one_tasksync_output_budget_per_round(tmp_path, local_round, monkeypatch, resume):
    manifest, tasks, _, students = local_round
    group = next(g for g in manifest["groups"] if g["domain"] == "app")
    task = tasks[group["id"]]
    task["source"] = "tasksync"
    budgets = []
    sample = tool_rollout.run_tool_domain

    def tool(task, *args, **kwargs):
        evidence = sample(task, *args)
        if task["id"] == group["id"]:
            limit = kwargs["tasksync_max_episode_output_tokens"]
            budgets.append(limit)
            if limit is not None:
                evidence["max_episode_output_tokens"] = limit
        return evidence

    monkeypatch.setattr(tool_rollout, "run_tool_domain", tool)
    if resume:
        online.collect_one(
            tmp_path,
            manifest,
            group,
            group["rollouts"][0],
            task,
            students[group["loop_num_passes"]],
            ("customer", "local"),
            tasksync_max_episode_output_tokens=None,
        )
    collect(tmp_path, local_round, [])
    assert budgets == [None if resume else 64_000] * 2


def test_five_domain_round_collects_and_grades_math_science(tmp_path, local_round, monkeypatch):
    _, _, _, students = local_round
    domains = (*DOMAINS, MATH_SCIENCE_DOMAIN)
    rows = [{"id": f"{domain}-{i}", "domain": domain} for domain in domains for i in range(7)]
    for row in rows:
        if row["domain"] == MATH_SCIENCE_DOMAIN:
            row.update(metadata={"reward_mode": "exact_integer"}, private={"gold_answer": "12"})
    levels = RouteLabels.from_levels(rows, dict.fromkeys((row["id"] for row in rows), "medium"))
    manifest = draw("release", rows, "policy", 4, each=8, difficulty=levels)
    correct_seeds = {
        group["id"]: group["rollouts"][0]["seed"]
        for group in manifest["groups"]
        if group["domain"] == MATH_SCIENCE_DOMAIN
    }

    def sample(task, student, seed, _):
        return {
            "finish_reason": "stop",
            "final_answer": "12" if seed == correct_seeds[task["id"]] else "13",
            "student_turns": [{"served_model": student[0]}],
            "assistant_output_tokens": [1],
        }

    monkeypatch.setattr(math_science, "run_math_science", sample)
    native_score = rewards.score
    monkeypatch.setattr(
        rewards,
        "score",
        lambda task, evidence: native_score(task, evidence) if task["id"] in correct_seeds else (0, 0),
    )
    online.collect(
        tmp_path,
        manifest,
        {row["id"]: row for row in rows},
        students,
        ("customer", "local"),
        {},
        workers=dict.fromkeys(domains, 1),
    )
    receipts = [json.loads(line) for line in (tmp_path / "receipts.jsonl").read_text().splitlines()]
    assert len(receipts) == 256
    graded = rewards.grade_phase(manifest, rows, receipts)
    groups = [group for group in graded["groups"] if group["domain"] == MATH_SCIENCE_DOMAIN]
    assert len(groups) == 7
    assert all(group["status"] == "update" and sum(o["raw"] for o in group["outcomes"]) == 1 for group in groups)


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


def test_failed_controls_release_rollout_capacity_before_receipts_are_written(tmp_path, local_round):
    manifest, tasks, _, student = local_round
    snapshots = []
    software = next(g for g in manifest["groups"] if g["id"] == "software-0")
    online.collect(
        tmp_path,
        manifest,
        tasks,
        student,
        ("customer", "local"),
        {software["id"]: failed_control()},
        workers=dict.fromkeys(DOMAINS, 1),
        spare=lambda ready, remaining, _: snapshots.append((ready.copy(), remaining.copy())),
    )
    ready, remaining = snapshots[0]
    assert ready == remaining
    assert sum(remaining.values()) == (len(manifest["groups"]) - 1) * manifest["generations"]


def test_all_software_down_blocks_round_and_resume_reuses_successes(tmp_path, local_round):
    manifest, _, calls, _ = local_round
    with pytest.raises(RuntimeError, match="No software group with enough receipts"):
        collect(tmp_path, local_round, {"software-0", "software-1"})
    assert not (tmp_path / "receipts.jsonl").exists()
    assert len(calls) == 12
    collect(tmp_path, local_round, set())
    assert Counter(calls) == Counter((g["id"], d["seed"]) for g in manifest["groups"] for d in g["rollouts"])
    # A resume also uses cached completed software episodes before consulting fixture readiness.
    collect(tmp_path, local_round, {"software-0", "software-1"})
    assert len(calls) == 16


def test_collection_publishes_receipts_when_every_app_group_is_partial(tmp_path, local_round, monkeypatch):
    _, tasks, calls, student = local_round
    labels = RouteLabels.from_levels(tasks.values(), dict.fromkeys(tasks, "medium"))
    manifest = draw("release", list(tasks.values()), "policy", 0, each=2, generations=4, difficulty=labels)
    original = online.collect_one

    def episode(folder, manifest, group, attempt, *args, **kwargs):
        if group["domain"] == "app" and attempt["index"] != 0:
            raise RuntimeError("episode worker interrupted")
        return original(folder, manifest, group, attempt, *args, **kwargs)

    monkeypatch.setattr(online, "collect_one", episode)
    collect(tmp_path, (manifest, tasks, calls, student), set())
    receipts = [json.loads(line) for line in (tmp_path / "receipts.jsonl").read_text().splitlines()]
    assert len(receipts) == 32
    assert {(r["id"], r["index"]) for r in receipts if "infrastructure_error" in r} == {
        (f"app-{i}", j) for i in range(2) for j in (1, 2, 3)
    }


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
    partial = {**missing, "outcomes": [*missing["outcomes"], {"raw": 0}, {"raw": 1}, {"raw": 1}]}
    with pytest.raises(oprd100.GraderUnavailable, match="app grader"):
        oprd100.ensure_grading_healthy({"groups": [missing, failed_fixture, missing, other]})
    for items in ([missing, tied], [missing, partial], [missing, broken], [broken, broken], [tied, tied]):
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
    (outage,) = (json.loads(line) for line in (tmp_path / "grading-errors.jsonl").read_text().splitlines())
    assert outage["event"] == "grader_unavailable"
    assert Path(outage["archived_grade"]).is_file() and outage["step"] == 0
    assert not commands and not (tmp_path / "checkpoints/pending.json").exists()

    # The controller regenerates the missing grade from the existing receipts on restart.
    def healthy_grader_or_update(cmd, **kwargs):
        commands.append(cmd)
        if cmd[2] == "competition.gemma12b.mixed_rl.rewards":
            grade.write_text(json.dumps({"groups": [graded_issue("app", "uniform_reward", None)]}))
        else:
            raise StopIteration("update invoked")

    monkeypatch.setattr(online, "catalog", lambda: ("release", []))
    monkeypatch.setattr(online.oprd100, "draw_next", lambda *_, **__: None)
    monkeypatch.setattr(online.subprocess, "run", healthy_grader_or_update)
    with pytest.raises(StopIteration, match="update invoked"):
        online.train(tmp_path, 1)
    assert receipts.read_text() == "frozen rollout bytes"
    assert [cmd[2] for cmd in commands] == [
        "competition.gemma12b.mixed_rl.rewards",
        "competition.gemma12b.mixed_rl.oprd100",
    ]


def test_grading_cli_journals_errors_and_preserves_them_on_regrade(tmp_path, local_round, monkeypatch):
    _, tasks, _, _ = local_round
    labels = RouteLabels.from_levels(tasks.values(), dict.fromkeys(tasks, "medium"))
    manifest = draw("release", list(tasks.values()), "policy", 0, each=1, generations=6, difficulty=labels)
    group = next(g for g in manifest["groups"] if g["domain"] == "research")
    manifest["groups"] = [group]
    folder = tmp_path / "rounds/round-0"
    folder.mkdir(parents=True)
    manifest_path, receipts_path, grade = (folder / name for name in ("round.json", "receipts.jsonl", "graded.json"))
    manifest_path.write_text(json.dumps(manifest))
    records = [
        {
            **{k: manifest[k] for k in ("policy", "release", "step")},
            **{k: group[k] for k in ("group", "id", "loop_num_passes")},
            **identity,
            "evidence": {"index": identity["index"], "private_payload": "do not copy the rollout payload"},
        }
        for identity in group["rollouts"][:5]
    ]
    records[3]["infrastructure_error"] = "RuntimeError: upstream call unavailable"
    episode = folder / "episodes" / group["group"] / "2.json"
    episode.parent.mkdir(parents=True)
    episode.write_text(json.dumps(records[2]))
    receipt_bytes = "\n".join(json.dumps(r) for r in records)
    receipts_path.write_text(receipt_bytes)
    monkeypatch.setattr(sys, "argv", ["rewards", str(manifest_path), str(receipts_path), str(grade)])
    monkeypatch.setattr(rewards, "catalog", lambda key: (key, list(tasks.values())))

    def broken_score(_, evidence):
        if evidence["index"] == 2:
            raise RuntimeError("verifier could not parse its report") from ValueError("native report has no verdict")
        reward = evidence["index"]
        return reward, reward

    monkeypatch.setattr(rewards, "score", broken_score)
    rewards.main()
    journal = tmp_path / "grading-errors.jsonl"
    first = journal.read_text()
    entries = [json.loads(line) for line in first.splitlines()]
    by_index = {row["index"]: row for row in entries}
    assert len(entries) == 3
    assert set(by_index) == {2, 3, 5}
    assert "private_payload" not in first
    assert by_index[2]["error"] == "RuntimeError: verifier could not parse its report"
    assert by_index[2]["traceback"][-1]["function"] == "broken_score"
    assert by_index[2]["seed"] == records[2]["seed"]
    assert by_index[2]["stage"] == "grading" and by_index[2]["receipt_line"] == 3
    assert by_index[2]["episode_receipt"] == str(episode)
    assert by_index[2]["cause"] == {"type": "ValueError", "message": "native report has no verdict"}
    assert by_index[3]["collection_error"] == records[3]["infrastructure_error"]
    assert by_index[5]["error"] == "missing_receipt"
    assert {entry["receipts"] for entry in by_index.values()} == {str(receipts_path)}
    assert {entry["id"] for entry in by_index.values()} == {group["id"]}
    assert len({entry["attempt"] for entry in by_index.values()}) == 1
    (first_grade,) = json.loads(grade.read_bytes())["groups"]
    assert first_grade["status"] == "invalid_group" and first_grade["graded_rollouts"] == 3

    monkeypatch.setattr(rewards, "score", lambda _, evidence: (float(evidence["index"] > 0),) * 2)
    rewards.main()
    history = journal.read_text()
    assert history.startswith(first)
    assert {json.loads(line)["index"] for line in history[len(first) :].splitlines()} == {3, 5}
    assert receipts_path.read_text() == receipt_bytes
    (graded,) = json.loads(grade.read_bytes())["groups"]
    assert graded["status"] == "update" and graded["graded_rollouts"] == 4
    assert graded["outcomes"][2]["raw"] == 1

    before_failure = grade.read_bytes()
    manifest_path.write_text("not JSON")
    with pytest.raises(json.JSONDecodeError):
        rewards.main()
    failure = json.loads(journal.read_text().splitlines()[-1])
    assert failure["event"] == "grader_failed" and failure["manifest"] == str(manifest_path)
    assert grade.read_bytes() == before_failure


def test_each_issue_keeps_one_guest_through_native_grading(tmp_path, local_round, monkeypatch):
    active, closes, grades = {}, [], []

    @contextmanager
    def guest(uid, directory):
        assert uid not in active
        active[uid] = f"socket-{uid}"
        try:
            yield active[uid]
        finally:
            del active[uid]
            closes.append(uid)

    def grade(task, samples, *, guest_socket, round_folder):
        assert round_folder == tmp_path
        uid = task["id"]
        grades.append((uid, guest_socket, active.get(uid), len(samples)))
        return [1, 1]

    monkeypatch.setattr(software_rollout, "shared_guest", guest)
    monkeypatch.setattr(patches, "grade_patches", grade)
    collect(tmp_path, local_round, set())
    assert sorted(grades) == [(f"software-{i}", f"socket-software-{i}", f"socket-software-{i}", 2) for i in range(2)]
    assert sorted(closes) == ["software-0", "software-1"] and not active
    grades.clear()
    collect(tmp_path, local_round, set())
    assert sorted(grades) == [(f"software-{i}", None, None, 2) for i in range(2)]
    assert len(closes) == 2 and not active


def test_native_timeout_leaves_one_issue_ungraded_and_uses_same_round_for_final_grading(
    tmp_path, local_round, monkeypatch, capsys
):
    manifest, tasks, _, _ = local_round
    calls = []
    proof = {"patch_sha256": "1234abcdef12", "source_timeout": 240}

    def grade(task, samples, *, guest_socket=None, round_folder, allow_timeouts=False):
        assert round_folder == tmp_path
        assert allow_timeouts == (guest_socket is None)
        calls.append((task["id"], guest_socket))
        if task["id"] == "software-0":
            if allow_timeouts:
                return [None, None]
            raise patches.SWETestTimeout(task["id"], proof)
        return [0.0, 1.0]

    monkeypatch.setattr(patches, "grade_patches", grade)
    monkeypatch.setattr(rewards, "replay_digest", lambda _: "test replay digest")
    monkeypatch.setattr(rewards, "score", lambda *_: (0.0, 0.0))
    collect(tmp_path, local_round, set())
    captured = capsys.readouterr().out
    assert "SWE test timed out; affected patches will remain ungraded" in captured
    assert "will retry" not in captured

    receipts = (json.loads(line) for line in (tmp_path / "receipts.jsonl").read_text().splitlines())
    graded = rewards.grade_phase(manifest, tasks.values(), receipts, round_folder=tmp_path)
    groups = {group["id"]: group for group in graded["groups"]}
    timeout = groups["software-0"]
    assert timeout["status"] == "invalid_group"
    assert timeout["outcomes"] == [{"error": "swe_test_timeout"}] * 2
    positive = groups["software-1"]
    assert positive["status"] == "invalid_group" and positive["graded_rollouts"] == 2
    assert {o["reward"] for o in positive["outcomes"]} == {0.0, 1.0}
    assert Counter(calls) == Counter(
        [
            ("software-0", "socket-software-0"),
            ("software-1", "socket-software-1"),
            ("software-0", None),
            ("software-1", None),
        ]
    )
    oprd100.ensure_grading_healthy(graded)


def test_patch_cache_uses_warm_socket_only_for_missing_distinct_diffs(tmp_path, monkeypatch):
    task = {"id": "issue", "source": "swe_smith", "env": {"dataset_revision": "r"}}
    calls = []

    def run(uid, spec, timeout, *, guest_socket):
        jobs = [json.loads(line) for line in spec.read_text().splitlines()]
        calls.append((uid, len(jobs), timeout, guest_socket))
        for job in jobs:
            diff = Path(job["patch"]).read_text()
            Path(job["receipt"]).write_text(json.dumps({"patch": diff, "raw": int(bool(diff))}))
        return 0

    monkeypatch.setattr(patches, "run_worker", run)
    monkeypatch.setattr(patches, "BASE", tmp_path)
    monkeypatch.setattr(patches, "asset_dir", lambda _: tmp_path)
    monkeypatch.setattr(patches, "grade", lambda _, data: data["raw"])
    diffs = ["fix", "", "fix"]
    assert patches.grade_patches(task, diffs, guest_socket="warm") == [1, 0, 1]
    assert patches.grade_patches(task, diffs) == [1, 0, 1]
    assert calls == [("issue", 2, 2100, "warm")]

    monkeypatch.setenv("HALO_SWE_PATCH_CPUS", "4")
    assert patches.grade_patches(task, diffs) == [1, 0, 1]
    assert patches.grade_patches(task, diffs) == [1, 0, 1]
    assert calls == [("issue", 2, 2100, "warm"), ("issue", 2, 2100, None)]

    monkeypatch.setenv("HALO_SWE_GUEST_CPUS", "8")
    assert patches.grade_patches(task, diffs) == [1, 0, 1]
    assert patches.grade_patches(task, diffs) == [1, 0, 1]
    assert calls[-2:] == [("issue", 2, 2100, None)] * 2 and len(calls) == 3


def test_swe_profile_resumes_the_saved_cpu_limit(tmp_path, monkeypatch):
    monkeypatch.delenv("HALO_SWE_PATCH_WORKERS", raising=False)
    monkeypatch.setenv("HALO_SWE_PATCH_CPUS", "4")
    monkeypatch.setenv("HALO_SWE_GUEST_CPUS", "8")
    online.bind_swe_grading(tmp_path)
    monkeypatch.delenv("HALO_SWE_PATCH_CPUS")
    monkeypatch.delenv("HALO_SWE_GUEST_CPUS")
    online.bind_swe_grading(tmp_path)
    assert os.environ["HALO_SWE_PATCH_CPUS"] == "4"
    assert os.environ["HALO_SWE_GUEST_CPUS"] == "8"

    monkeypatch.setenv("HALO_SWE_GUEST_CPUS", "4")
    with pytest.raises(ValueError, match="already uses another SWE grading profile"):
        online.bind_swe_grading(tmp_path)

    (tmp_path / "swe-grading.json").write_text('{"patch_cpus":4}')
    monkeypatch.delenv("HALO_SWE_GUEST_CPUS")
    online.bind_swe_grading(tmp_path)
    assert os.environ["HALO_SWE_GUEST_CPUS"] == "4"


def test_inconclusive_patch_retains_bounded_native_diagnostics_separately(tmp_path, monkeypatch):
    task = {"id": "issue", "source": "swe_smith", "env": {"dataset_revision": "r"}}

    def run(uid, spec, timeout, *, guest_socket):
        receipt = Path(json.loads(spec.read_text())["receipt"])
        logs = receipt.with_name("logs-" + receipt.stem)
        logs.mkdir()
        (logs / "native-receipt.json").write_bytes(b"{}")
        (logs / "test_output.txt").write_bytes(b"x" * (2 * 1024**2 + 1))
        return 1

    monkeypatch.setattr(patches, "run_worker", run)
    monkeypatch.setattr(patches, "BASE", tmp_path)
    with pytest.raises(RuntimeError, match="incomplete"):
        patches.grade_patches(task, ["unscorable"])
    folder = next((tmp_path / "software/patch-cache").iterdir())
    assert not list(folder.glob("*.json"))
    (proof,) = (folder / "diagnostics").glob("*/*")
    assert proof.name == "native-receipt.json" and proof.read_bytes() == b"{}"


@pytest.mark.parametrize("spare_status", [0, 75])
def test_patch_batch_borrows_one_guest_and_falls_back_when_busy(tmp_path, monkeypatch, spare_status):
    jobs = []
    for i in range(5):
        path = tmp_path / str(i)
        path.write_text(str(i))
        jobs.append((path, tmp_path / f"{i}.json"))
    calls = []

    def local(uid, batch):
        calls.append(("warm", [p.name for p, _ in batch]))
        return 0

    def extra(uid, batch):
        calls.append(("extra", [p.name for p, _ in batch]))
        return spare_status

    monkeypatch.setattr(software_batch, "run_local", local)
    monkeypatch.setattr(software_batch, "run_extra", extra)
    assert software_batch.grade_batch("issue", jobs, True) == 0
    assert ("extra", ["1", "3"]) in calls and ("warm", ["0", "2", "4"]) in calls
    assert (("warm", ["1", "3"]) in calls) == (spare_status == 75)


def test_native_patch_batch_runs_two_isolated_graders_and_reuses_duplicates(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(PATCH_CPUS_ENV, raising=False)
    monkeypatch.delenv("HALO_SWE_PATCH_WORKERS", raising=False)
    barrier = Barrier(2)
    jobs = []
    for i, text in enumerate(("first", "second", "first")):
        patch = tmp_path / f"{i}.diff"
        patch.write_text(text)
        jobs.append((patch, tmp_path / f"{i}.json"))
    observed = []

    def run(command, *, cwd):
        path, receipt = map(Path, command[-2:])
        observed.append((path, Path(cwd)))
        barrier.wait(timeout=5)
        receipt.write_text(path.read_text())
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(software_batch.subprocess, "run", run)
    assert not software_batch.run_local("issue", jobs)
    assert {path for path, _ in observed} == {jobs[0][0], jobs[1][0]}
    assert len({cwd for _, cwd in observed}) == 2
    assert [receipt.read_text() for _, receipt in jobs] == ["first", "second", "first"]


def test_full_guest_patch_cpu_setting_serializes_local_batch(tmp_path, monkeypatch):
    monkeypatch.setenv(PATCH_CPUS_ENV, "4")
    monkeypatch.delenv("HALO_SWE_PATCH_WORKERS", raising=False)
    jobs = [(tmp_path / f"{i}.diff", tmp_path / f"{i}.json") for i in range(2)]
    for path, _ in jobs:
        path.write_text(path.name)
    seen = []

    def local(iid, group):
        seen.append(group)
        return False

    def unexpected_pool(*_):
        pytest.fail("A patch using all guest CPUs must run alone")

    monkeypatch.setattr(software_batch, "run_patch_group", local)
    monkeypatch.setattr(software_batch, "ThreadPoolExecutor", unexpected_pool)
    assert not software_batch.run_local("issue", jobs)
    assert seen == [[job] for job in jobs]
    monkeypatch.setenv("HALO_SWE_PATCH_WORKERS", "2")
    with pytest.raises(ValueError, match="with 4 CPUs per patch"):
        software_batch.run_local("issue", jobs)


def test_socket_handoff_checks_issue_and_runs_the_native_batch_in_a_clean_cwd(tmp_path):
    # Only the harness Python is stubbed; execute the real shell launcher/socket guards.
    launcher = Path(software_rollout.WORKER)
    runner = tmp_path / "private_record/.venv-swe/bin/python"
    runner.parent.mkdir(parents=True)
    report = tmp_path / "observed.json"
    runner.symlink_to(sys.executable)
    batch = tmp_path / "competition/gemma12b/mixed_rl/software_batch.py"
    batch.parent.mkdir(parents=True)
    batch.write_text(
        "import json, os, sys\n"
        f"with open({str(report)!r}, 'w') as f: json.dump([sys.orig_argv[1:], os.getcwd(), dict(os.environ)], f)\n"
    )
    slot_dir = str(tmp_path / "worker-slots")
    env = {
        **os.environ,
        "HALO_SWE_CHECKOUT": str(tmp_path),
        PATCH_CPUS_ENV: "4",
        "HALO_SWE_SLOT_DIR": slot_dir,
        "UNRELATED_ROLLOUT_TOKEN": "dummy",
    }
    with TemporaryDirectory(dir="/tmp", prefix="halo-swe-") as name, socket.socket(socket.AF_UNIX) as sock:
        # tempfile can include underscores but production mktemp generates only alnum.
        directory = Path(name)
        path = directory / "docker.sock"
        sock.bind(str(path))
        (directory / "instance").write_text("correct-issue\n")
        args = [
            "bash",
            str(launcher),
            "--reuse-guest",
            str(path),
            "--instance",
            "incorrect",
            "--batch",
            str(tmp_path / "jobs.jsonl"),
        ]
        assert subprocess.run(args, env=env, capture_output=True).returncode != 0
        assert not report.exists()
        args[-3] = "correct-issue"
        subprocess.run(args, env=env, check=True, capture_output=True)
        arguments, cwd, clean_env = json.loads(report.read_text())
        assert arguments == ["-m", "competition.gemma12b.mixed_rl.software_batch", "--borrow-guest", *args[-4:]]
        assert clean_env["DOCKER_HOST"] == "unix://" + str(path) and clean_env["SMITH_TRAIN_PYTHON"] == str(runner)
        assert clean_env[PATCH_CPUS_ENV] == "4"
        assert clean_env["HALO_SWE_SLOT_DIR"] == slot_dir
        assert "UNRELATED_ROLLOUT_TOKEN" not in clean_env
        assert Path(cwd).parent == directory and not Path(cwd).exists()


def test_delayed_fixture_never_occupies_a_software_worker(tmp_path, local_round, monkeypatch):
    manifest, tasks, calls, student = local_round
    first, second = [g["id"] for g in manifest["groups"] if g["domain"] == "software"]
    control = Future()
    original = software_rollout.run_software

    def actor(task, *args, **kwargs):
        if task["id"] == second and not control.done():
            control.set_result(second)
        return original(task, *args, **kwargs)

    monkeypatch.setattr(software_rollout, "run_software", actor)
    # Bound a regression in which the first task blocks the only available actor worker.
    watchdog = Timer(4, lambda: control.set_exception(TimeoutError()) if not control.done() else None)
    watchdog.start()
    try:
        online.collect(
            tmp_path,
            manifest,
            tasks,
            student,
            ("customer", "local"),
            {first: control},
            workers=dict.fromkeys(DOMAINS, 1),
        )
    finally:
        watchdog.cancel()
    assert [uid for uid, _ in calls if uid in (first, second)][0] == second
    assert control.result() == second


@pytest.fixture
def serving_round(local_round):
    _, tasks, *_ = local_round
    labels = RouteLabels.from_levels(tasks.values(), dict.fromkeys(tasks, "medium"))
    return draw("release", list(tasks.values()), "policy", 0, each=2, generations=8, difficulty=labels)


def test_expanded_software_workers_admit_only_two_rollouts_per_issue(
    tmp_path, local_round, serving_round, monkeypatch
):
    _, tasks, _, students = local_round
    executor = online.ThreadPoolExecutor
    actor = software_rollout.run_software
    initial = Counter()
    start = Event()

    class RecordingExecutor(executor):
        def submit(self, fn, *args, **kwargs):
            if not start.is_set() and args and isinstance(args[0], dict) and args[0].get("domain") == "software":
                initial[args[0]["id"]] += 1
            return super().submit(fn, *args, **kwargs)

    def wait_to_run(*args, **kwargs):
        assert start.wait(timeout=5)
        return actor(*args, **kwargs)

    monkeypatch.setattr(online, "ThreadPoolExecutor", RecordingExecutor)
    monkeypatch.setattr(software_rollout, "run_software", wait_to_run)
    online.collect(
        tmp_path,
        serving_round,
        tasks,
        students,
        ("customer", "local"),
        {},
        workers={**dict.fromkeys(DOMAINS, 1), "software": 12},
        spare=lambda *_: start.set(),
    )
    assert initial == {"software-0": 2, "software-1": 2}
    receipts = [json.loads(line) for line in (tmp_path / "receipts.jsonl").read_text().splitlines()]
    assert Counter(r["id"] for r in receipts) == dict.fromkeys(tasks, 8)


@pytest.fixture
def gpu_servers(monkeypatch):
    changed = Condition()
    active = {}
    launches = []
    block_start = Event()
    blocked = Event()
    cancelled = Event()

    @contextmanager
    def model(checkpoint, alias, port, gpu, logfile, *, cancel=None, **kwargs):
        with changed:
            assert gpu not in active
            assert port not in [other_port for _, other_port in active.values()]
            active[gpu] = (alias, port)
            launches.append((alias, checkpoint))
            changed.notify_all()
        try:
            if block_start.is_set():
                blocked.set()
                assert cancel is not None and cancel.wait(timeout=5)
                cancelled.set()
                raise CancelledError
            yield f"http://127.0.0.1:{port}/v1"
        finally:
            with changed:
                del active[gpu]
                changed.notify_all()

    def wait_for(*aliases):
        with changed:
            expected = Counter(aliases)
            matches = changed.wait_for(lambda: Counter(a for a, _ in active.values()) == expected, timeout=3)
            assert matches, (active, expected)

    monkeypatch.setattr(online, "server", model)
    return SimpleNamespace(
        wait_for=wait_for, launches=launches, block_start=block_start, blocked=blocked, cancelled=cancelled
    )


def test_all_available_gpus_follow_the_remaining_depth(tmp_path, serving_round, gpu_servers):
    with ExitStack() as stack:
        students, customer, rebalance = online.round_servers(stack, "new-student", "policy", tmp_path, serving_round)
        assert {depth: pair[0] for depth, pair in students.items()} == {d: f"policy-p{d}" for d in (1, 2, 3)}
        assert customer[0] == "gemma-base" and customer[1]
        gpu_servers.wait_for("policy-p1", "policy-p2", "policy-p3", "gemma-base")
        # The pending two-pass episode needs its home server once its fixture becomes ready.
        rebalance(Counter({3: 5}), Counter({2: 1, 3: 5}), 1)
        gpu_servers.wait_for("policy-p2", "policy-p3", "policy-p3", "gemma-base")
        rebalance(Counter({3: 5}), Counter({3: 5}), 0)
        gpu_servers.wait_for(*(["policy-p3"] * 4))
    gpu_servers.wait_for()
    assert Counter(alias for alias, _ in gpu_servers.launches) == Counter(
        {"policy-p1": 1, "policy-p2": 1, "policy-p3": 4, "gemma-base": 1}
    )


@pytest.mark.parametrize(
    ("depths", "replicas"),
    [([2] * 32, ("policy-p2",) * 3), ([1] * 18 + [2] * 14, ("policy-p1", "policy-p2", "policy-p2"))],
)
def test_two_pass_max_rollout_fills_the_four_gpu_slots(tmp_path, gpu_servers, depths, replicas):
    manifest = {
        "groups": [
            {
                "group": str(index),
                "domain": "support" if index < 8 else "research",
                "loop_num_passes": depth,
                "rollouts": [{"index": draw} for draw in range(8)],
            }
            for index, depth in enumerate(depths)
        ],
    }
    with ExitStack() as stack:
        students, _, rebalance = online.round_servers(stack, "new-student", "policy", tmp_path, manifest)
        assert students[3][1] is None
        gpu_servers.wait_for(*replicas, "gemma-base")
        remaining = Counter({2: 10})
        rebalance(remaining, remaining, 0)
        gpu_servers.wait_for(*(["policy-p2"] * 4))


@pytest.mark.parametrize("count", [3, 4, 5])
def test_small_auxiliary_tail_keeps_warm_replicas(tmp_path, serving_round, gpu_servers, count):
    manifest = dict(serving_round, groups=[g for g in serving_round["groups"] if g["loop_num_passes"] < 3])
    with ExitStack() as stack:
        _, _, rebalance = online.round_servers(
            stack, "new-student", "policy", tmp_path, manifest, auxiliary_gpus=(0, 1, 2, 3)
        )
        before = list(gpu_servers.launches)
        remaining = Counter({2: count})
        rebalance(remaining, remaining, 2)
        if count > 4:
            gpu_servers.wait_for("policy-p2", "policy-p2", "policy-p2", "gemma-base")
    gpu_servers.wait_for()
    if count <= 4:
        assert gpu_servers.launches == before


def test_ending_a_round_cancels_replica_startup(tmp_path, serving_round, gpu_servers):
    with ExitStack() as stack:
        _, _, rebalance = online.round_servers(stack, "new-student", "policy", tmp_path, serving_round)
        gpu_servers.block_start.set()
        rebalance(Counter({3: 5}), Counter({3: 5}), 0)
        assert gpu_servers.blocked.wait(timeout=3)
    assert gpu_servers.cancelled.is_set()
    gpu_servers.wait_for()


def test_failed_optional_gpu_can_follow_a_later_depth(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(online, "monotonic", lambda: now[0])
    routes = ReplicaRoutes({1: "p1-primary", 3: "p3-primary"})

    @contextmanager
    def launch(depth, gpu, cancel):
        if depth == 1:
            raise RuntimeError("transient startup failure")
        yield f"p{depth}-gpu{gpu}"

    with ExitStack() as stack:
        slot = online.RolloutSlot(stack, 3, None, None, stack.enter_context(ExitStack()), routes, launch)
        slot.move(1)
        assert slot.transition.result(timeout=5) is None
        assert not slot.available()
        assert slot.depth is None
        now[0] += online.REPLICA_RETRY_SECONDS
        assert slot.available()
        slot.move(3)
        assert slot.transition.result(timeout=5) == "p3-gpu3"
        assert slot.available()
        assert routes.release_idle_replica(3, slot.url)


def test_only_an_idle_redundant_backend_can_change_depth():
    routes = ReplicaRoutes({1: "home"})
    routes.add(1, "spare")
    with routes.request(1) as active:
        assert active == "home"
        assert not routes.release_idle_replica(1, active)
        assert routes.release_idle_replica(1, "spare")
    assert not routes.release_idle_replica(1, "home")


def test_router_preserves_native_request_and_two_turns_can_use_different_replicas():
    seen = []

    class Backend(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            assert self.path == "/v1/chat/completions"
            seen.append((self.server.server_port, body))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ExitStack() as stack, httpx.Client(trust_env=False) as client:
        urls = []
        for _ in range(3):
            backend = stack.enter_context(ThreadingHTTPServer(("127.0.0.1", 0), Backend))
            thread = Thread(target=backend.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
            thread.start()
            stack.callback(thread.join)
            stack.callback(backend.shutdown)
            urls.append(f"http://127.0.0.1:{backend.server_port}/v1")
        primary, other, extra = urls
        routes, endpoints = stack.enter_context(route_students({1: primary, 2: other}))
        routes.add(1, extra)
        for depth, seed in [(1, 33), (1, 34), (2, 10)]:
            body = json.dumps(
                {"model": f"policy-p{depth}", "messages": [{"role": "user", "content": "Ready ✓"}], "seed": seed}
            ).encode()
            reply = client.post(
                endpoints[depth] + "/chat/completions", content=body, headers={"Content-Type": "application/json"}
            )
            assert reply.status_code == 200 and reply.content == body
            assert seen[-1][1] == body
        assert [f"http://127.0.0.1:{port}/v1" for port, _ in seen] == [primary, extra, other]
        assert client.get(endpoints[1] + "/forbidden").status_code == 404


def test_resume_starts_four_replicas_only_for_outstanding_depth(tmp_path, serving_round, gpu_servers):
    # Simulate a partial round with five missing receipts for one three-pass SWE issue.
    target = next(g for g in serving_round["groups"] if g["domain"] == "software" and g["loop_num_passes"] == 3)
    for group in serving_round["groups"]:
        directory = tmp_path / "episodes" / group["group"]
        directory.mkdir(parents=True)
        for draw_slot in group["rollouts"]:
            if group != target or draw_slot["index"] >= 5:
                (directory / f"{draw_slot['index']}.json").write_text("{}")
    with ExitStack() as stack:
        students, customer, _ = online.round_servers(stack, "new-student", "policy", tmp_path, serving_round)
        assert customer == ("gemma-base", None)
        assert students[3][0] == "policy-p3" and students[3][1]
        gpu_servers.wait_for(*(["policy-p3"] * 4))
    gpu_servers.wait_for()
    assert gpu_servers.launches == [("policy-p3", "new-student")] * 4
