"""Regression tests for optimizer-update schedules and the round updater's actual arguments."""

import json
from argparse import Namespace
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import pytest

from competition.gemma12b.mixed_rl import oprd100, pool, routing_scores, software_reward
from competition.gemma12b.mixed_rl.oprd100 import REFERENCE, STUDENT, TEACHER, schedule, updater_command
from competition.gemma12b.mixed_rl.test_oprd_checkpoints import manifest, publish


def test_v6_replay_default_unchanged_and_explicit_opt_in(tmp_path):
    args = (tmp_path / "round", tmp_path / "student", tmp_path / "next", 1)
    config = {"student_model": oprd100.E4B_INKLING_ARCH_V6_MODEL, "update_trainer": "halo"}
    original = updater_command(*args, **config)
    assert "--shared-replay" not in original
    assert original == updater_command(*args, **config, shared_replay="off")
    for mode in ("verify", "offload", "balanced"):
        command = updater_command(*args, **config, shared_replay=mode)
        idx = command.index("--shared-replay")
        assert command[idx + 1] == mode and command[:idx] + command[idx + 2:] == original
    with pytest.raises(ValueError, match="v6"):
        updater_command(*args, student_model=oprd100.E4B_INKLING_ARCH_V5_MODEL, shared_replay="offload")


def test_100_update_schedule():
    rates = [schedule(i) for i in range(1, 101)]
    assert [row["lr"] for row in rates[:5]] == pytest.approx([1e-6, 2e-6, 3e-6, 4e-6, 5e-6])
    assert {row["lr"] for row in rates[5:]} == {5e-6}
    assert rates[0]["lambda_plus"] == 0.5
    assert rates[19]["lambda_plus"] == pytest.approx(0.5 * 25 / 44)
    assert rates[43]["lambda_plus"] > 0
    assert all(row["lambda_plus"] == 0 for row in rates[44:])
    assert all(row["lambda_minus"] == 0 for row in rates)
    for i in (0, 101):
        with pytest.raises(ValueError):
            schedule(i)


def test_e4b_plan_and_update_command(tmp_path, monkeypatch, capsys):
    run_dir = tmp_path / "inkling-e4b-oprd100"
    monkeypatch.setattr(oprd100, "E4B_RUN", run_dir)
    filtered_run = run_dir.with_name(f"{run_dir.name}-exclude-zero-of-eight")
    assert oprd100.run_settings(None, student_model="e4b") == (filtered_run, oprd100.E4B_RECIPE)
    args = Namespace(command="plan", run_dir=None, student_model="e4b")
    oprd100.run(args)
    plan = json.loads(capsys.readouterr().out)
    assert Path(plan["run_dir"]) == filtered_run
    assert plan["exclude_zero_of_eight"]
    assert Path(plan["student"]) == oprd100.E4B_STUDENT
    assert Path(plan["teacher"]) == TEACHER
    assert plan["recipe"] == oprd100.E4B_RECIPE
    assert plan["release"] == oprd100.E4B_RELEASE
    assert plan["teacher_reference"] is None
    assert plan["reference_source"] == "student"
    assert plan["guidance_direction"] == "reverse-kl"
    assert plan["weight_decay"] == 0.01
    assert (plan["updates"], plan["problems_per_round"], plan["rollouts_per_problem"]) == (100, 32, 8)
    assert plan["rollout_sampling"] == {"thinking": True, "temperature": 1.0, "top_p": 1.0, "top_k": -1}
    assert plan["eval_sampling"] == {"thinking": True, "temperature": 1.0, "top_p": 0.95, "top_k": 64}
    assert plan["evaluation_updates"] == [20, 40, 60, 80, 100]

    args.problems_per_round = 16
    oprd100.run(args)
    small = json.loads(capsys.readouterr().out)
    assert Path(small["run_dir"]) == tmp_path / "inkling-e4b-oprd100-16x8-exclude-zero-of-eight"
    assert (small["problems_per_round"], small["rollouts_per_problem"], small["release"]) == (16, 8, plan["release"])
    args.tasksync_min_one_from_round = 19
    oprd100.run(args)
    assert json.loads(capsys.readouterr().out)["tasksync_min_one_from_round"] == 19
    args.exclude_zero_of_eight = False
    oprd100.run(args)
    unfiltered = json.loads(capsys.readouterr().out)
    assert Path(unfiltered["run_dir"]) == tmp_path / "inkling-e4b-oprd100-16x8"
    assert not unfiltered["exclude_zero_of_eight"]
    assert "tasksync_min_one_from_round" not in unfiltered

    rates = [schedule(i, student_model="e4b") for i in range(1, 101)]
    assert [row["lr"] for row in rates[:5]] == pytest.approx([2e-7, 4e-7, 6e-7, 8e-7, 1e-6])
    assert {row["lr"] for row in rates[5:]} == {1e-6}
    assert rates[0]["lambda_plus"] == 0.5
    assert rates[43]["lambda_plus"] == pytest.approx(0.5 / 44)
    assert all(row["lambda_plus"] == 0 for row in rates[44:])
    assert all(row["lambda_minus"] == 0 for row in rates)
    with pytest.raises(ValueError, match="through 100"):
        schedule(101, student_model="e4b")

    cli = updater_command(Path("round"), oprd100.E4B_STUDENT, Path("next"), 20, student_model="e4b")
    assert Path(cli[cli.index("--student") + 1]) == oprd100.E4B_STUDENT
    assert Path(cli[cli.index("--teacher") + 1]) == TEACHER
    assert cli[cli.index("--reference-source") + 1] == "student"
    assert cli[cli.index("--guidance-direction") + 1] == "reverse-kl"
    assert cli[cli.index("--support-top-k") + 1] == "100"
    assert float(cli[cli.index("--lr") + 1]) == 1e-6
    assert float(cli[cli.index("--weight-decay") + 1]) == 0.01
    assert "--full-loop-backprop" in cli and "--reference" not in cli
    with pytest.raises(ValueError, match="E4B recipe requires"):
        oprd100.run_settings(None, "checkpoint", "logit-delta", student_model="e4b")


def test_dory_e4b_has_isolated_checkpoints_and_uses_e4b_training_settings(capsys):
    def plan(model):
        oprd100.run(Namespace(command="plan", run_dir=None, student_model=model))
        return json.loads(capsys.readouterr().out)

    inkling = plan("e4b")
    dory = plan("e4b-dory")
    assert dory == {
        **inkling,
        "student": str(oprd100.E4B_DORY_STUDENT),
        "run_dir": str(oprd100.E4B_DORY_RUN.with_name(f"{oprd100.E4B_DORY_RUN.name}-exclude-zero-of-eight")),
        "recipe": oprd100.E4B_DORY_RECIPE,
    }
    assert all(dory[key] != inkling[key] for key in ("student", "run_dir", "recipe"))
    cli = updater_command(Path("round"), oprd100.E4B_DORY_STUDENT, Path("next"), 20, student_model="e4b-dory")
    inkling_cli = updater_command(Path("round"), oprd100.E4B_STUDENT, Path("next"), 20, student_model="e4b")
    index = inkling_cli.index("--student") + 1
    inkling_cli[index] = str(oprd100.E4B_DORY_STUDENT)
    assert cli == inkling_cli


def test_stock_e4b_opd_keeps_stock_schedule_and_frozen_teacher(tmp_path, capsys):
    model = oprd100.STOCK_E4B_OPD_MODEL
    oprd100.run(
        Namespace(
            command="plan",
            run_dir=tmp_path,
            student_model=model,
            no_swe=True,
            depth_counts=(32, 0, 0),
            lr_warmup_updates=10,
            evaluation_panel="dev-v2.0",
        )
    )
    plan = json.loads(capsys.readouterr().out)
    assert plan["student"] == str(oprd100.student_checkpoint(oprd100.STOCK_E4B_MODEL))
    assert plan["teacher"] == str(TEACHER) and plan["teacher_reference"] is None
    assert plan["advantage_source"] == "sampled-token-opd" and plan["update_trainer"] == "halo"
    assert plan["evaluation_updates"] == [20] and plan["evaluation_depths"] == [1]
    assert plan["rollouts_per_problem"] == 8 and plan["weight_decay"] == 0.01
    for update in (1, 10, 20):
        assert schedule(update, student_model=model, lr_warmup_updates=10) == schedule(
            update, student_model=oprd100.STOCK_E4B_MODEL, lr_warmup_updates=10
        )
        cmd = updater_command(
            tmp_path, oprd100.student_checkpoint(model), tmp_path / "next", update, student_model=model
        )
        assert "--token-opd" in cmd and "--parallel-students" in cmd and "--full-loop-backprop" not in cmd
        assert (cmd[cmd.index("--teacher") + 1], cmd[cmd.index("--update-trainer") + 1]) == (str(TEACHER), "halo")


def test_stock_e4b_oprd_stops_at_20_with_100_update_schedule(tmp_path, capsys):
    model = oprd100.STOCK_E4B_OPRD_MODEL
    oprd100.run(
        Namespace(
            command="plan",
            run_dir=tmp_path,
            student_model=model,
            no_swe=True,
            depth_counts=(32, 0, 0),
            lr_warmup_updates=10,
            oprd_anneal_updates=50,
            until_update=20,
            evaluation_panel="dev-v2.0",
        )
    )
    plan = json.loads(capsys.readouterr().out)
    assert plan["student"] == str(oprd100.student_checkpoint(oprd100.STOCK_E4B_MODEL))
    assert plan["update_trainer"] == "halo"
    assert (plan["updates"], plan["stop_after_update"], plan["oprd_anneal_updates"]) == (100, 20, 50)
    assert plan["evaluation_updates"] == [20] and plan["evaluation_depths"] == [1]
    assert plan["reference_source"] == "student" and plan["guidance_direction"] == "reverse-kl"
    assert plan["milestones"]["20"]["lambda_plus"] == pytest.approx(0.5 * 30 / 49)
    assert plan["milestones"]["50"]["lambda_plus"] == 0

    for step, strength in ((20, 0.5 * 30 / 49), (50, 0.0)):
        command = updater_command(
            tmp_path,
            Path(plan["student"]),
            tmp_path / "next",
            step,
            student_model=model,
            oprd_anneal_updates=50,
        )
        assert float(command[command.index("--strength") + 1]) == pytest.approx(strength)
        assert command[command.index("--update-trainer") + 1] == "halo"
        assert "--token-opd" not in command and "--full-loop-backprop" not in command
        if strength:
            assert command[command.index("--teacher") + 1] == str(TEACHER)
        else:
            assert "--teacher" not in command


def test_fixed_p3_inkling_grpo_uses_the_original_student_without_guidance(tmp_path, capsys):
    model = oprd100.E4B_INKLING_GRPO_MODEL
    depth_counts = (0, 0, 32)
    oprd100.run(
        Namespace(
            command="plan",
            run_dir=tmp_path,
            student_model=model,
            no_swe=True,
            depth_counts=depth_counts,
            lr_warmup_updates=10,
            evaluation_panel="dev-v2.0",
        )
    )
    plan = json.loads(capsys.readouterr().out)
    assert Path(plan["student"]) == oprd100.E4B_STUDENT
    assert plan["teacher"] is plan["teacher_reference"] is None
    assert plan["update_trainer"] == "halo"
    assert plan["updates"] == 20 and plan["evaluation_updates"] == [20] and plan["evaluation_depths"] == [3]
    assert plan["loop_backprop_passes"] == 0
    assert all(
        schedule(i, student_model=model, lr_warmup_updates=10)
        == {"lr": 1e-6 * min(i / 10, 1.0), "lambda_plus": 0.0, "lambda_minus": 0.0}
        for i in range(1, 21)
    )
    cmd = updater_command(tmp_path, oprd100.E4B_STUDENT, tmp_path / "next", 1, student_model=model)
    assert "--teacher" not in cmd and "--reference" not in cmd
    assert "--full-loop-backprop" in cmd and "--parallel-students" in cmd
    assert cmd[cmd.index("--update-trainer") + 1] == "halo"
    with pytest.raises(ValueError, match="--depth-counts 0 0 32"):
        oprd100.run_settings(tmp_path, student_model=model, no_swe=True, depth_counts=(12, 10, 10))


@pytest.mark.parametrize(
    ("model", "depth_counts", "warmup"),
    [(model, None, None) for model in oprd100.E4B_STUDENT_MODELS]
    + [
        ("e4b", (12, 10, 10), 10),
        ("e4b", (0, 0, 32), 10),
        (oprd100.E4B_INKLING_ARCH_V2_MODEL, (16, 16, 0), 10),
        (oprd100.E4B_INKLING_ARCH_V2_MODEL, (24, 8, 0), 10),
        (oprd100.E4B_INKLING_ARCH_V3_MODEL, (12, 20, 0), 10),
    ],
)
def test_no_swe_draw_and_backprop_recipe(tmp_path, monkeypatch, capsys, model, depth_counts, warmup):
    monkeypatch.setattr(oprd100, "MODELS", tmp_path / "models")
    two_pass = model in oprd100.E4B_TWO_PASS_MODELS
    expected_counts = (0, 32, 0) if two_pass and depth_counts is None else depth_counts
    fixed_depth = 2 if expected_counts == (0, 32, 0) else 3 if expected_counts == (0, 0, 32) else None
    last_pass = model != oprd100.E4B_INKLING_FULL_MODEL and fixed_depth is None
    anneal = 50 if warmup else None
    oprd100.run(
        Namespace(
            command="plan",
            run_dir=None,
            student_model=model,
            no_swe=True,
            last_pass_backprop=last_pass,
            depth_counts=depth_counts,
            lr_warmup_updates=warmup,
            oprd_anneal_updates=anneal,
        )
    )
    plan = json.loads(capsys.readouterr().out)
    quotas = dict.fromkeys(pool.NON_SWE_DOMAINS, 8)
    assert plan["domain_counts"] == quotas
    assert plan["release"] == oprd100.E4B_NO_SWE_RELEASE
    assert plan["depth_counts"] == dict(zip(("1", "2", "3"), expected_counts or (20, 6, 6), strict=True))
    expected_depths = [1, 2] if two_pass else [1, 2, 3]
    assert plan["evaluation_depths"] == ([fixed_depth] if fixed_depth is not None else expected_depths)
    assert plan["loop_backprop_passes"] == int(last_pass)
    assert plan["oprd_anneal_updates"] == (anneal or 45)
    assert plan["min_graded_rollouts"] == 4
    assert plan["recovery_interval"] == 5 and plan["evaluation_panel"] == "half"
    suffix = "-last-pass" if last_pass else ""
    if expected_counts:
        suffix += f"-depth-{'-'.join(map(str, expected_counts))}"
    if warmup:
        suffix += "-warmup-10-anneal-50"
        assert plan["lr_warmup_updates"] == 10
        assert plan["milestones"]["1"]["lr"] == pytest.approx(1e-7)
        assert plan["milestones"]["5"]["lr"] == pytest.approx(5e-7)
        assert plan["milestones"]["10"]["lr"] == pytest.approx(1e-6)
        assert plan["milestones"]["49"]["lambda_plus"] == pytest.approx(0.5 / 49)
        assert plan["milestones"]["50"]["lambda_plus"] == 0
    assert plan["run_dir"].endswith(f"-no-swe-{oprd100.E4B_NO_SWE_RELEASE[:8]}{suffix}")
    assert plan["recipe"].endswith(f"-no-swe{suffix}")
    assert plan["exclude_zero_of_eight"] and not plan["verified_swe_only"]
    command = updater_command(
        Path("round"),
        Path("student"),
        Path("next"),
        1,
        student_model=model,
        last_pass_backprop=last_pass,
        lr_warmup_updates=warmup,
        oprd_anneal_updates=anneal,
    )
    assert ("--last-pass-backprop" in command) is last_pass
    assert ("--full-loop-backprop" in command) is not last_pass
    if warmup:
        assert float(command[command.index("--lr") + 1]) == pytest.approx(1e-7)
        for step, expected in ((49, 0.5 / 49), (50, 0), (51, 0)):
            args = updater_command(
                Path("round"), Path("student"), Path("next"), step, student_model=model, oprd_anneal_updates=anneal
            )
            assert float(args[args.index("--strength") + 1]) == pytest.approx(expected)

    rows = [{"id": f"{d}-{i}", "domain": d} for d in ("software", *pool.NON_SWE_DOMAINS) for i in range(9)]
    excluded = {f"{d}-0" for d in pool.NON_SWE_DOMAINS}
    scores = Namespace(scores={r["id"]: 0.5 for r in rows}, excluded=excluded, sha256="scores")
    labels = oprd100.RouteLabels.from_levels(rows, {r["id"]: "medium" for r in rows})
    monkeypatch.setattr(oprd100, "catalog", lambda key: (key, rows))
    monkeypatch.setattr(oprd100, "policy_revision", lambda _: "policy")
    monkeypatch.setattr(oprd100, "actor_rows", lambda *_: [])
    monkeypatch.setattr(oprd100.RouteLabels, "load", lambda *_, **__: labels)
    monkeypatch.setattr(oprd100.RoutingScores, "load", lambda *_, **__: scores)
    if fixed_depth is not None:
        monkeypatch.setattr(routing_scores, "midpoint_quantiles", lambda *_: pytest.fail("Fixed depth ranked the draw"))
    release_manifest = tmp_path / "release.manifest.json"
    release_manifest.write_text("{}")
    monkeypatch.setattr(oprd100, "release_path", lambda *_: release_manifest)
    state = Namespace(update=0, next_round=0, student=Path(plan["student"]), records={})
    prior_versions = dict.fromkeys(oprd100.support_prompt.SUPPORT_DOMAINS, "v4")
    oprd100.draw_next(
        state, tmp_path, student_model=model, no_swe=True, depth_counts=depth_counts, support_role_guidance=prior_versions
    )
    stored = tmp_path / "rounds/round-0/round.json"
    original = stored.read_bytes()
    round_plan = json.loads(original)
    assert round_plan["release"] == oprd100.E4B_NO_SWE_RELEASE
    versions = dict.fromkeys(oprd100.support_prompt.SUPPORT_DOMAINS, oprd100.support_prompt.SUPPORT_ROLE_GUIDANCE_VERSION)
    assert round_plan["support_role_guidance"] == prior_versions
    assert Counter(g["domain"] for g in round_plan["groups"]) == quotas
    assert Counter(str(g["loop_num_passes"]) for g in round_plan["groups"]) == Counter(plan["depth_counts"])
    assert {g["id"] for g in round_plan["groups"]} == {r["id"] for r in rows if r["domain"] in quotas} - excluded
    assert all(len(g["rollouts"]) == 8 for g in round_plan["groups"])
    oprd100.draw_next(
        state, tmp_path, student_model=model, no_swe=True, depth_counts=depth_counts,
        support_role_guidance={**versions, "telecom": False},
    )
    assert stored.read_bytes() == original
    with pytest.raises(ValueError, match="different domain set"):
        oprd100.draw_next(state, tmp_path, student_model=model)
    if depth_counts:
        different_counts = (8, 24, 0) if two_pass else (20, 6, 6)
        with pytest.raises(ValueError, match="different depth counts"):
            oprd100.draw_next(state, tmp_path, student_model=model, no_swe=True, depth_counts=different_counts)
    if two_pass:
        expected_arch = model.removeprefix("e4b-inkling-")
        assert Path(plan["student"]).name == f"looped-gemma-4-E4B-it-{expected_arch}"
        assert f"-{expected_arch}-oprd100-" in plan["run_dir"]
        assert f"-{expected_arch}-no-swe" in plan["recipe"]
        with pytest.raises(ValueError, match="only one- and two-pass"):
            oprd100.draw_next(state, tmp_path, student_model=model, no_swe=True, depth_counts=(0, 0, 32))

    monkeypatch.setattr(oprd100, "E4B_NO_SWE_RELEASE", "new-default-release")
    state.records[0] = {"manifest_sha256": pool.digest(pool.canonical(round_plan))}
    state.next_round = 1
    oprd100.draw_next(state, tmp_path, student_model=model, no_swe=True, depth_counts=depth_counts)
    next_round = json.loads((tmp_path / "rounds/round-1/round.json").read_bytes())
    assert next_round["release"] == round_plan["release"]
    assert next_round["support_role_guidance"] == versions
    if fixed_depth is not None:
        for routed in (round_plan, next_round):
            assert routed["routing"]["strategy"] == "fixed-depth"
            for group in routed["groups"]:
                assert group["loop_num_passes"] == fixed_depth and "q" not in group and "routing_score" not in group
                pool.verify_group(routed, group)


def test_v3_pass_specific_ple_uses_separate_run_and_checkpoint_recipe(tmp_path, monkeypatch):
    monkeypatch.setattr(oprd100, "MODELS", tmp_path / "models")
    monkeypatch.setattr(oprd100, "BASE", tmp_path / "runs")
    model = oprd100.E4B_INKLING_ARCH_V3_MODEL
    config = oprd100.student_checkpoint(model) / "config.json"
    config.parent.mkdir(parents=True)
    config.write_text('{"inkling_arch_version": "3.0"}')
    settings = {"student_model": model, "no_swe": True, "depth_counts": (0, 32, 0)}
    legacy_dir, legacy_recipe = oprd100.run_settings(None, **settings)
    assert legacy_dir.name.startswith("inkling-e4b-arch-v3-oprd100-")
    assert legacy_recipe.startswith(f"{oprd100.E4B_RECIPE}-arch-v3-no-swe")
    with oprd100.checkpoint_run(legacy_dir, config.parent, legacy_recipe):
        pass

    config.write_text('{"inkling_arch_version": "3.0", "inkling_pass_specific_ple": true}')
    run_dir, recipe = oprd100.run_settings(None, **settings)
    assert run_dir.name.startswith("inkling-e4b-arch-v3-ple-oprd100-")
    assert recipe.startswith(f"{oprd100.E4B_RECIPE}-arch-v3-ple-no-swe")
    assert oprd100.run_settings(legacy_dir, **settings) == (legacy_dir, recipe)
    with pytest.raises(ValueError, match="different base or recipe"), oprd100.checkpoint_run(
        legacy_dir, config.parent, recipe
    ):
        pytest.fail("A PLE run reused legacy checkpoint ownership")


@pytest.mark.parametrize(
    ("model", "version"),
    [
        (oprd100.E4B_INKLING_ARCH_V4_MODEL, "v4"),
        (oprd100.E4B_INKLING_ARCH_V5_MODEL, "v5"),
        (oprd100.E4B_INKLING_ARCH_V6_MODEL, "v6"),
    ],
)
def test_mixed_inkling_plan_stops_at_60_and_skips_automatic_evaluation(capsys, model, version):
    oprd100.run(
        Namespace(
            command="plan",
            run_dir=None,
            student_model=model,
            no_swe=True,
            depth_counts=(12, 20, 0),
            depth_difficulty_weight=0.2,
            lr_warmup_updates=10,
            oprd_anneal_updates=30,
            until_update=60,
            evaluation_panel="dev-v2.0",
            skip_intermediate_evals=True,
            archive_model_every=10,
            latest_optimizer_only=True,
            update_trainer="halo",
        )
    )
    plan = json.loads(capsys.readouterr().out)
    assert Path(plan["student"]).name == f"looped-gemma-4-E4B-it-arch-{version}"
    assert Path(plan["run_dir"]).name.startswith(f"inkling-e4b-arch-{version}-oprd100-")
    assert plan["depth_counts"] == {"1": 12, "2": 20, "3": 0}
    assert plan["depth_difficulty_weight"] == 0.2 and plan["loop_backprop_passes"] == 0
    assert plan["stop_after_update"] == 60
    assert plan["oprd_anneal_updates"] == 30 and plan["milestones"]["30"]["lambda_plus"] == 0
    assert plan["evaluation_updates"] == [] and plan["evaluation_depths"] == [1, 2]
    assert plan["archive_model_every"] == 10 and plan["latest_optimizer_only"]
    assert plan["update_trainer"] == "halo"


def test_tasksync_filter_starts_at_requested_round_and_replays_saved_draws(tmp_path, monkeypatch):
    rows = [
        {"id": f"{domain}-{i}", "domain": domain, "prompt": "test", "source": "awm" if domain == "app" else domain}
        for domain in pool.AGENT_DOMAINS
        for i in range(11)
    ]
    rows.append({"id": "weak", "domain": "app", "prompt": "test", "source": "tasksync"})
    labels = oprd100.RouteLabels.from_levels(rows, {row["id"]: "hard" for row in rows})
    scores = Namespace(
        scores=dict.fromkeys(labels.levels, 0.125), excluded=frozenset(), tasksync_below_one={"weak"}, sha256="frozen"
    )
    scores.scores["weak"] = 0.025
    monkeypatch.setattr(pool, "BASE", tmp_path)
    metadata = pool.release_path(oprd100.E4B_NO_SWE_RELEASE, ".manifest.json")
    metadata.parent.mkdir()
    metadata.write_text("{}")
    monkeypatch.setattr(oprd100, "catalog", lambda key: (key, rows))
    monkeypatch.setattr(oprd100, "policy_revision", lambda _: "policy")
    monkeypatch.setattr(oprd100.RouteLabels, "load", lambda *_, **__: labels)
    monkeypatch.setattr(oprd100.RoutingScores, "load", lambda *_, **__: scores)
    options = {"student_model": oprd100.E4B_INKLING_ARCH_V6_MODEL, "no_swe": True, "depth_counts": (12, 20, 0)}
    state = Namespace(next_round=17, student=tmp_path, update=17, records={})

    def sample(start=None):
        oprd100.draw_next(state, tmp_path, tasksync_min_one_from_round=start, **options)
        return (tmp_path / f"rounds/round-{state.next_round}/round.json").read_bytes()

    before = sample(19)
    assert "tasksync_min_one_from_round" not in json.loads(before)
    assert "weak" in {g["id"] for g in json.loads(before)["groups"]}
    assert sample(1) == before
    state.records[17] = {"manifest_sha256": pool.digest(before)}
    state.next_round = state.update = 18
    for enabled, start in ((False, 19), (True, 0)):
        legacy = pool.draw(
            oprd100.E4B_NO_SWE_RELEASE,
            rows,
            "policy",
            state.next_round,
            each=8,
            no_swe=True,
            difficulty=labels,
            routing_scores=scores,
            exclude_zero_of_eight=enabled,
            tasksync_min_one_from_round=start,
        )
        assert "weak" in {g["id"] for g in legacy["groups"]}
        assert "tasksync_min_one_from_round" not in legacy
    after = sample(19)
    selected = json.loads(after)
    assert selected["tasksync_min_one_from_round"] == 19
    assert "weak" not in {g["id"] for g in selected["groups"]}
    assert len(selected["groups"]) == 32
    assert sample(0) == after
    state.records[18] = {"manifest_sha256": pool.digest(after)}
    state.next_round = state.update = 19
    assert json.loads(sample())["tasksync_min_one_from_round"] == 19


def test_v3_difficulty_weight_is_distinct_and_survives_redraw(tmp_path, monkeypatch, capsys):
    options = {
        "student_model": oprd100.E4B_INKLING_ARCH_V3_MODEL,
        "no_swe": True,
        "depth_counts": (12, 20, 0),
        "depth_difficulty_weight": 0.2,
    }
    oprd100.run(Namespace(run_dir=None, command="plan", **options))
    plan = json.loads(capsys.readouterr().out)
    assert plan["routing_strategy"] == oprd100.DEPTH_DIFFICULTY_ROUTING[0.2]
    assert plan["depth_difficulty_weight"] == 0.2
    assert plan["depth_counts"] == {"1": 12, "2": 20, "3": 0}
    assert plan["updates"] == 100 and plan["loop_backprop_passes"] == 0
    assert plan["routing_strategy"] in plan["recipe"] and plan["routing_strategy"] in plan["run_dir"]
    with pytest.raises(ValueError, match="mixed --depth-counts"):
        oprd100.run_settings(tmp_path, **{**options, "depth_counts": (0, 32, 0)})

    rows = [{"id": f"{domain}-{i}", "domain": domain} for domain in pool.NON_SWE_DOMAINS for i in range(8)]
    labels = oprd100.RouteLabels.from_levels(rows, {row["id"]: "medium" for row in rows})
    scores = Namespace(scores={row["id"]: i / len(rows) for i, row in enumerate(rows)}, excluded=(), sha256="scores")
    # The redraw checks the saved release for a verified SWE derivation.
    monkeypatch.setattr(pool, "BASE", tmp_path)
    metadata = pool.release_path(oprd100.E4B_NO_SWE_RELEASE, ".manifest.json")
    metadata.parent.mkdir()
    metadata.write_text('{"derivation": {}}')
    monkeypatch.setattr(oprd100, "catalog", lambda key: (key, rows))
    monkeypatch.setattr(oprd100, "policy_revision", lambda _: "policy")
    monkeypatch.setattr(oprd100, "actor_rows", lambda *_: [])
    monkeypatch.setattr(oprd100.RouteLabels, "load", lambda *_, **__: labels)
    monkeypatch.setattr(oprd100.RoutingScores, "load", lambda *_, **__: scores)
    state = Namespace(next_round=0, student=tmp_path, update=0, records={})
    oprd100.draw_next(state, tmp_path, **options)
    saved = tmp_path / "rounds/round-0/round.json"
    original = saved.read_bytes()
    manifest = json.loads(original)
    assert manifest["routing"]["strategy"] == plan["routing_strategy"]
    assert Counter(row["loop_num_passes"] for row in manifest["groups"]) == {1: 12, 2: 20}
    oprd100.draw_next(state, tmp_path, **options)
    assert saved.read_bytes() == original
    with pytest.raises(ValueError, match="different difficulty routing weight"):
        oprd100.draw_next(state, tmp_path, **{**options, "depth_difficulty_weight": None})
    state.next_round = 1
    state.records[0] = {"manifest_sha256": pool.digest(original)}
    oprd100.draw_next(state, tmp_path, **options)
    next_round = json.loads((tmp_path / "rounds/round-1/round.json").read_bytes())
    assert next_round["routing"]["strategy"] == plan["routing_strategy"]


@pytest.mark.parametrize(
    "student_model", [model for model in oprd100.E4B_STUDENT_MODELS if model not in oprd100.E4B_TWO_PASS_MODELS]
)
def test_e4b_draw_pins_release_and_respects_stored_round(tmp_path, monkeypatch, student_model):
    release_choices = []
    draw_sizes = []
    scores_used = []

    def catalog(key):
        release_choices.append(key)
        return key, []

    def draw(release, *_, each, difficulty, previous_routing, routing_scores, exclude_zero_of_eight, no_swe):
        assert not no_swe
        draw_sizes.append(each)
        scores_used.append(routing_scores)
        routing = (
            {"scores_sha256": routing_scores, "exclude_zero_of_eight": exclude_zero_of_eight}
            if previous_routing is None
            else previous_routing
        )
        return {"release": release, "each": each, "routing": routing}

    monkeypatch.setattr(oprd100, "catalog", catalog)
    monkeypatch.setattr(oprd100, "policy_revision", lambda _: "policy")
    monkeypatch.setattr(oprd100, "draw", draw)
    monkeypatch.setattr(oprd100, "actor_rows", lambda *_: [])
    full_manifest = tmp_path / "full-pool.manifest.json"
    pool.atomic(full_manifest, pool.canonical({}))
    monkeypatch.setattr(oprd100, "release_path", lambda *_: full_manifest)
    monkeypatch.setattr(oprd100.RouteLabels, "load", lambda *_, **__: "labels")
    monkeypatch.setattr(oprd100.RoutingScores, "load", lambda release, *_, expected_sha256: expected_sha256 or release)

    state = Namespace(update=0, next_round=0, student=oprd100.E4B_STUDENT, records={})
    oprd100.draw_next(state, tmp_path, student_model=student_model)
    assert release_choices == [oprd100.E4B_RELEASE]
    assert draw_sizes == [8]
    assert scores_used == [oprd100.E4B_RELEASE]
    old_round = tmp_path / "rounds/round-0/round.json"
    assert json.loads(old_round.read_bytes())["routing"]["exclude_zero_of_eight"] is True
    old_round.write_text(json.dumps({"release": release_choices[0], "each": 4, "routing": {}}))
    monkeypatch.setattr(oprd100, "E4B_RELEASE", "advanced")
    oprd100.draw_next(state, tmp_path, student_model=student_model)
    assert release_choices == [release_choices[0]] * 2
    assert draw_sizes[-1] == 4
    assert scores_used[-1] is None

    state.records[0] = {"manifest_sha256": pool.digest(old_round.read_bytes())}
    state.next_round = 1
    oprd100.draw_next(state, tmp_path, student_model=student_model)
    assert release_choices[-1] == "advanced"
    assert draw_sizes[-1] == 4
    resumed_bytes = (tmp_path / "rounds/round-1/round.json").read_bytes()
    resumed = json.loads(resumed_bytes)
    assert resumed["routing"]["exclude_zero_of_eight"] is False

    state.records[1] = {"manifest_sha256": pool.digest(resumed_bytes)}
    state.next_round = 2
    oprd100.draw_next(state, tmp_path, student_model=student_model, problems_per_round=16, exclude_zero_of_eight=True)
    with pytest.raises(ValueError, match="different exclusion setting"):
        oprd100.draw_next(
            state, tmp_path, student_model=student_model, problems_per_round=32, exclude_zero_of_eight=False
        )
    oprd100.draw_next(state, tmp_path, student_model=student_model, problems_per_round=32)
    assert draw_sizes[-2:] == [4, 4]
    assert scores_used[-2:] == ["advanced", "advanced"]

    state.update = oprd100.update_limit(student_model)
    with pytest.raises(ValueError, match=f"{state.update}-update run is complete"):
        oprd100.draw_next(state, tmp_path, student_model=student_model)


def test_verified_e4b_release_admits_new_controls_and_respects_active_exclusions(tmp_path, monkeypatch):
    monkeypatch.setattr(pool, "BASE", tmp_path)
    rows = [
        {"id": iid, "domain": "software", "source": "swe_smith", "env": {"id": iid}}
        for iid in ("ready", "new", "excluded")
    ] + [{"id": "other-domain", "domain": "support", "source": "other"}]
    levels = {row["id"]: "easy" for row in rows}
    base = pool.publish(rows, {}, {}, "panel", [], levels=levels, activate=False)
    monkeypatch.setattr(oprd100, "E4B_RELEASE", base["release"])
    active = pool.publish(rows[:2], {}, {}, "panel", [], levels={row["id"]: "easy" for row in rows[:2]})
    verified = {"ready", "excluded"}
    monkeypatch.setattr(software_reward, "is_ready", lambda row: row["id"] in verified)
    monkeypatch.setattr(oprd100, "materialize", lambda _: None)

    first = oprd100.verified_e4b_release()
    assert {row["id"] for row in pool.catalog(first)[1]} == {"ready", "other-domain"}
    assert first == oprd100.verified_e4b_release()
    verified.add("new")
    second = oprd100.verified_e4b_release()
    assert {row["id"] for row in pool.catalog(second)[1]} == {"ready", "new", "other-domain"}
    assert {row["id"] for row in pool.catalog(first)[1]} == {"ready", "other-domain"}
    assert pool.catalog()[0] == active["release"]
    original_manifest = pool.release_path(base["release"], ".manifest.json").read_bytes()
    pool.publish(rows, {}, {}, "panel", [], levels=levels)
    verified.add("excluded")
    assert oprd100.verified_e4b_release() == base["release"]
    assert pool.release_path(base["release"], ".manifest.json").read_bytes() == original_manifest


def test_verified_swe_epochs_consume_new_tasks_before_reusing_old_tasks(tmp_path, monkeypatch):
    monkeypatch.setattr(pool, "BASE", tmp_path)
    run = tmp_path / "run"

    def release(software_count):
        rows = [
            {"id": f"{domain}-{i}", "domain": domain, "source": "test", "prompt": f"{domain} task {i}"}
            for domain in (*pool.DOMAINS, pool.MATH_SCIENCE_DOMAIN)
            for i in range(software_count if domain == "software" else 4)
        ]
        return pool.publish(
            rows,
            {},
            {},
            "panel",
            [],
            levels={row["id"]: "easy" for row in rows},
            activate=False,
            derivation={"verified_swe_source_release": "base"},
        )["release"]

    def scores(key, rows, difficulty, *, expected_sha256):
        value = oprd100.RoutingScores.from_rows(key, rows, difficulty)
        assert expected_sha256 is None or expected_sha256 == value.sha256
        return value

    current = release(6)
    monkeypatch.setattr(oprd100, "verified_e4b_release", lambda: current)
    monkeypatch.setattr(oprd100, "policy_revision", lambda _: "policy")
    monkeypatch.setattr(oprd100.RoutingScores, "load", scores)
    base = tmp_path / "initial-student"

    def draw(checkpoint):
        oprd100.draw_next(checkpoint, run, student_model="e4b")
        data = (run / "rounds" / f"round-{checkpoint.next_round}" / "round.json").read_bytes()
        manifest = json.loads(data)
        selected = {g["id"] for g in manifest["groups"] if g["domain"] == "software"}
        return data, selected, manifest["routing"].get("swe_epoch")

    _, original_rows = pool.catalog(current)
    labels = oprd100.RouteLabels.load(original_rows, release=current)
    old = pool.draw(
        current,
        original_rows,
        "policy",
        0,
        difficulty=labels,
        routing_scores=scores(current, original_rows, labels, expected_sha256=None),
    )
    pool.atomic(run / "rounds/round-0/round.json", pool.canonical(old))
    with oprd100.checkpoint_run(run, base, "recipe") as checkpoint:
        first, used, first_epoch = draw(checkpoint)
        assert len(used) == 4
        assert first_epoch is None
        pending = checkpoint.begin_round(json.loads(first))

    current = release(8)
    with oprd100.checkpoint_run(run, base, "recipe") as checkpoint:
        assert draw(checkpoint)[0] == first
        assert checkpoint.begin_round(json.loads(first)) == pending
        checkpoint.finish_round()
        assert checkpoint.update == 0 and checkpoint.next_round == 1
        with pytest.raises(ValueError, match="requires --verified-swe-only"):
            oprd100.draw_next(checkpoint, run, student_model="e4b", verified_swe_only=False)
        second, added, second_epoch = draw(checkpoint)
        assert len(added) == 3
        assert not (used & added)
        assert added & {"software-6", "software-7"}
        assert second_epoch == {"number": 1, "used_ids": sorted(used | added)}
        checkpoint.begin_round(json.loads(second))
        checkpoint.finish_round()

    current = release(9)
    with oprd100.checkpoint_run(run, base, "recipe") as checkpoint:
        assert checkpoint.update == 0 and checkpoint.next_round == 2
        _, crossing, next_epoch = draw(checkpoint)
    tail = {f"software-{i}" for i in range(9)} - used - added
    assert len(crossing) == 3 and len(tail) == 2
    assert tail <= crossing
    assert next_epoch == {"number": 2, "used_ids": sorted(crossing - tail)}


def test_resume_loads_frozen_routing_scores_without_live_gym_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(pool, "BASE", tmp_path)
    rows = [{"id": "gym", "domain": "software", "source": "swe_gym"}]
    manifest = pool.publish(rows, {}, {}, "panel", [], levels={"gym": "hard"}, activate=False)
    release = manifest["release"]
    _, rows = pool.catalog(release)
    labels = oprd100.RouteLabels.load(rows, release=release)

    def observations(wins):
        return {"gym": {"attempts": 8, "successes": wins, "same_required_test_list": True}}

    monkeypatch.setattr(routing_scores, "_gym_measurements", lambda _: observations(1))
    saved = routing_scores.materialize(release)
    monkeypatch.setattr(routing_scores, "_gym_measurements", lambda _: observations(5))
    archived = routing_scores.RoutingScores.load(release, rows, labels, expected_sha256=saved["sha256"])
    assert archived.scores == {"gym": 0.125}
    assert archived.excluded == {"gym"}
    with pytest.raises(ValueError, match="does not match the frozen evidence"):
        routing_scores.RoutingScores.load(release, rows, labels)


def test_swe_epoch_starts_with_draws_from_legacy_completed_rounds(tmp_path):
    old = {
        "routing": {},
        "groups": [{"id": "prior-swe", "domain": "software"}, {"id": "prior-app", "domain": "app"}],
    }
    data = pool.canonical(old)
    pool.atomic(tmp_path / "rounds/round-0/round.json", data)
    checkpoints = Namespace(next_round=1, records={0: {"manifest_sha256": pool.digest(data)}})
    assert oprd100.swe_epoch_start(checkpoints, tmp_path) == {"number": 1, "used_ids": ["prior-swe"]}


@pytest.mark.parametrize("n", [1, 20, 45, 100])
def test_updater_uses_cross_model_reference_and_full_gradients(n):
    cli = updater_command(Path("round"), STUDENT, Path("next"), n)

    def value(flag):
        return cli[cli.index(flag) + 1]

    assert Path(value("--teacher")) == TEACHER
    assert Path(value("--reference")) == REFERENCE
    assert value("--guidance-direction") == "logit-delta"
    assert value("--prefix-reuse") == "all"
    assert value("--replay-offload") == "adaptive"
    assert value("--support-top-k") == "100"
    assert "--require-full-sampling" in cli
    assert "--full-loop-backprop" in cli
    assert float(value("--lr")) == schedule(n)["lr"]
    assert float(value("--strength")) == schedule(n)["lambda_plus"]
    assert float(value("--negative-scale")) == 0.0


@pytest.mark.parametrize(
    ("guidance_direction", "suffix", "recipe", "other_recipe"),
    [
        ("logit-delta", "-student-ref", oprd100.STUDENT_REFERENCE_RECIPE, oprd100.REVERSE_KL_RECIPE),
        ("reverse-kl", "-student-ref-reverse-kl", oprd100.REVERSE_KL_RECIPE, oprd100.STUDENT_REFERENCE_RECIPE),
    ],
)
def test_detached_student_reference_selects_its_own_run_and_update(
    tmp_path, monkeypatch, capsys, guidance_direction, suffix, recipe, other_recipe
):
    monkeypatch.setattr(oprd100, "RUN", tmp_path / "default")
    args = Namespace(
        command="plan",
        run_dir=None,
        reference_source="student",
        guidance_direction=guidance_direction,
        prefix_reuse="frozen",
        replay_offload="host",
    )
    oprd100.run(args)
    plan = json.loads(capsys.readouterr().out)
    run_dir = Path(plan["run_dir"])
    assert run_dir == tmp_path / f"default{suffix}"
    assert plan["reference_source"] == "student" and plan["teacher_reference"] is None
    assert plan["guidance_direction"] == guidance_direction
    assert plan["prefix_reuse"] == "frozen"
    assert plan["replay_offload"] == "host"
    folder = run_dir / "rounds/round-0"
    folder.mkdir(parents=True)
    record = manifest(0)
    (folder / "round.json").write_text(json.dumps(record))
    (folder / "graded.json").write_text(json.dumps({"groups": []}))

    def update(cli, **kwargs):
        assert cli[cli.index("--reference-source") + 1] == "student"
        assert cli[cli.index("--guidance-direction") + 1] == guidance_direction
        assert cli[cli.index("--prefix-reuse") + 1] == "frozen"
        assert cli[cli.index("--replay-offload") + 1] == "host"
        assert "--reference" not in cli
        assert Path(cli[cli.index("--teacher") + 1]) == TEACHER
        publish(Path(cli[cli.index("--output") + 1]), 1, record)

    monkeypatch.setattr(oprd100.subprocess, "run", update)
    args.command, args.round_index, args.run_dir = "update", 0, run_dir
    oprd100.run(args)
    with oprd100.checkpoint_run(run_dir, STUDENT, recipe) as checkpoints:
        assert checkpoints.update == 1
    with (
        pytest.raises(ValueError, match="different base or recipe"),
        oprd100.checkpoint_run(run_dir, STUDENT, other_recipe),
    ):
        pytest.fail("A different guidance direction opened this run.")


def test_reverse_kl_requires_student_reference(tmp_path):
    args = Namespace(
        command="draw", run_dir=tmp_path / "run", reference_source="checkpoint", guidance_direction="reverse-kl"
    )
    with pytest.raises(ValueError, match="requires --reference-source student"):
        oprd100.run(args)
    assert not args.run_dir.exists()


def publish_evaluation(cli, *, evaluation_panel="half", evaluation_depths=(1, 2, 3)):
    assert Path(cli[0]) == oprd100.TRAINING_RUNTIME / "bin/python"
    assert "--baseline" not in cli and "--baseline-cache" not in cli
    candidate = Path(cli[cli.index("--checkpoint") + 1]).resolve()
    output = Path(cli[cli.index("--output") + 1])
    depth_index = cli.index("--depths") + 1
    assert cli[depth_index:] == [*map(str, evaluation_depths), f"--{evaluation_panel}-panel"]
    suffix = "-p3" if evaluation_depths == (3,) else ""
    summary = {}
    if evaluation_panel == oprd100.DEV_PANEL:
        suffix += f"-support-{oprd100.support_prompt.SUPPORT_ROLE_GUIDANCE_VERSION}"
        summary["support_agent_prompt"] = oprd100.support_prompt.guidance_identity()
    assert output.name == f"eval-{candidate.name.removeprefix('update-')}-pass1-{evaluation_panel}-five{suffix}"
    output.mkdir(exist_ok=True)
    plan = {
        "checkpoints": {"candidate": str(candidate)},
        "depths": list(evaluation_depths),
        "panel": evaluation_panel,
    }
    if evaluation_panel == oprd100.DEV_PANEL:
        plan["dev_dataset_sha256"] = oprd100.DEV_PANEL_SHA256
        plan["appworld_max_episode_output_tokens"] = oprd100.APPWORLD_MAX_EPISODE_OUTPUT_TOKENS
        plan["support_customer_max_output_tokens"] = oprd100.SUPPORT_CUSTOMER_MAX_OUTPUT_TOKENS
        plan.update(summary)
    (output / "plan.json").write_text(json.dumps(plan))
    (output / "summary.json").write_text(json.dumps(summary))


@pytest.mark.parametrize(
    ("evaluation_panel", "depth_counts", "evaluation_depths", "skip_intermediate_evals"),
    [(panel, None, (1, 2, 3), False) for panel in ("half", "full", oprd100.DEV_PANEL)]
    + [(oprd100.DEV_PANEL, (0, 0, 32), (3,), skip) for skip in (False, True)],
)
def test_step20_evaluation_retries_without_repeating_the_optimizer(
    tmp_path, monkeypatch, evaluation_panel, depth_counts, evaluation_depths, skip_intermediate_evals
):
    student_model = "e4b" if depth_counts else "12b"
    _, recipe = oprd100.run_settings(tmp_path, student_model=student_model, depth_counts=depth_counts)
    student = oprd100.student_checkpoint(student_model)
    with oprd100.checkpoint_run(tmp_path, student, recipe) as checkpoints:
        for i in range(19):
            record = manifest(i)
            publish(checkpoints.begin_round(record), i + 1, record)
            checkpoints.finish_round()
    current = manifest(19)
    folder = tmp_path / "rounds/round-19"
    folder.mkdir(parents=True)
    (folder / "round.json").write_text(json.dumps(current))
    (folder / "graded.json").write_text(json.dumps({"groups": []}))
    updates = []
    evaluations = []

    def subprocess_run(cli, **kwargs):
        if "--graded" in cli:
            path = Path(cli[cli.index("--output") + 1])
            updates.append(path)
            publish(path, 20, current)
        else:
            path = Path(cli[cli.index("--checkpoint") + 1])
            assert (path / "optimizer.pt").is_file()
            assert (path.parent / "history/round-19.json").is_file()
            assert not (path.parent / "pending.json").exists()
            evaluations.append(path)
            if len(evaluations) == 1:
                raise RuntimeError("interrupted evaluation")
            publish_evaluation(cli, evaluation_panel=evaluation_panel, evaluation_depths=evaluation_depths)

    monkeypatch.setattr(oprd100.subprocess, "run", subprocess_run)
    args = Namespace(
        command="update",
        run_dir=tmp_path,
        round_index=19,
        evaluation_panel=evaluation_panel,
        depth_counts=depth_counts, student_model=student_model,
        skip_intermediate_evals=skip_intermediate_evals,
    )
    if skip_intermediate_evals:
        oprd100.run(args)
    else:
        with pytest.raises(RuntimeError, match="interrupted evaluation"):
            oprd100.run(args)
    oprd100.run(args)
    oprd100.run(args)
    assert updates == [tmp_path / "checkpoints/update-20"]
    assert evaluations == ([] if skip_intermediate_evals else updates * 2)


def test_inkling_full_runs_ten_constant_lr_steps_and_evaluates_at_ten(capsys):
    model = oprd100.E4B_INKLING_FULL_MODEL
    student = oprd100.E4B_STUDENT
    oprd100.run(Namespace(command="plan", run_dir=None, student_model=model, no_swe=True))
    plan = json.loads(capsys.readouterr().out)
    assert plan["student"] == str(student)
    assert plan["loop_backprop_passes"] == 0
    assert plan["updates"] == 10
    assert plan["evaluation_updates"] == [10]
    assert list(oprd100.evaluation_updates(9, student_model=model)) == []
    assert all(schedule(step, student_model=model)["lr"] == oprd100.E4B_PEAK_LR for step in range(1, 11))
    assert schedule(1, student_model="e4b-dory")["lr"] < oprd100.E4B_PEAK_LR
    assert schedule(10, student_model=model)["lambda_plus"] == schedule(10, student_model="e4b-dory")["lambda_plus"]
    args = updater_command(Path("round"), student, Path("next"), 1, student_model=model)
    assert "--full-loop-backprop" in args


def test_manual_evaluations_preserve_legacy_results_and_pin_the_milestone(tmp_path, monkeypatch):
    legacy = [tmp_path / name / "summary.json" for name in ("eval-20-pass1", "eval-20-pass1-quick-five")]
    for original in legacy:
        original.parent.mkdir()
        original.write_text('{"legacy":true}')
    for step in (20, 40):
        checkpoint = tmp_path / "checkpoints" / f"update-{step}"
        checkpoint.mkdir(parents=True)
        (checkpoint / "oprd_update.json").touch()
    monkeypatch.setattr(oprd100, "checkpoint_run", lambda *_: nullcontext(Namespace(update=40)))
    evaluations = []

    def evaluate(cli, **kwargs):
        evaluations.append(Path(cli[cli.index("--output") + 1]))
        publish_evaluation(cli)

    monkeypatch.setattr(oprd100.subprocess, "run", evaluate)
    args = Namespace(command="evaluate20", run_dir=tmp_path, student_model="e4b-dory")
    oprd100.run(args)
    args.command, args.update = "evaluate", 20
    oprd100.run(args)
    args.update = 40
    oprd100.run(args)
    assert all(original.read_text() == '{"legacy":true}' for original in legacy)
    assert evaluations == [tmp_path / "eval-20-pass1-half-five", tmp_path / "eval-40-pass1-half-five"]
    plan_path = evaluations[-1] / "plan.json"
    plan = json.loads(plan_path.read_bytes())
    assert plan["checkpoints"] == {"candidate": str(tmp_path / "checkpoints/update-40")}
    plan_path.write_text(json.dumps({**plan, "panel": "quick"}))
    with pytest.raises(ValueError, match="different panel"):
        oprd100.run(args)
    plan["checkpoints"]["candidate"] = str(tmp_path / "checkpoints/update-20")
    plan_path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="different checkpoint or depth plan"):
        oprd100.run(args)


def test_dev_v2_guidance_preserves_historical_milestones_and_versions_fresh_results(tmp_path, monkeypatch):
    options = {"evaluation_panel": oprd100.DEV_PANEL, "evaluation_depths": (3,)}
    checkpoint = tmp_path / "checkpoints/update-20"
    old = oprd100.milestone_eval_path(tmp_path, 20, legacy_support=True, **options)
    old.mkdir()
    plan = {
        "panel": oprd100.DEV_PANEL, "depths": [3], "checkpoints": {"candidate": str(checkpoint)},
        "dev_dataset_sha256": oprd100.DEV_PANEL_SHA256,
        "appworld_max_episode_output_tokens": oprd100.APPWORLD_MAX_EPISODE_OUTPUT_TOKENS,
        "support_customer_max_output_tokens": oprd100.SUPPORT_CUSTOMER_MAX_OUTPUT_TOKENS,
    }
    (old / "plan.json").write_text(json.dumps(plan))
    (old / "summary.json").write_text("{}")
    monkeypatch.setattr(oprd100.subprocess, "run", lambda *_, **__: pytest.fail("Re-evaluated a historical milestone"))
    oprd100.evaluate_if_due(tmp_path, 20, student_model="e4b", **options)
    assert oprd100.checkpoint_retention(tmp_path, no_swe=True, **options)["milestone_evaluated"](20)

    checkpoint.mkdir(parents=True)
    (checkpoint / "oprd_update.json").touch()
    monkeypatch.setattr(oprd100.subprocess, "run", lambda cli, **_: publish_evaluation(cli, **options))
    oprd100.evaluate_milestone(tmp_path, 20, student_model="e4b", **options)
    new = oprd100.milestone_eval_path(tmp_path, 20, **options)
    assert old != new and json.loads((old / "plan.json").read_text()) == plan
    (new / "summary.json").write_text("{}")
    with pytest.raises(ValueError, match="different τ² agent prompt"):
        oprd100.evaluate_milestone(tmp_path, 20, student_model="e4b", **options)
