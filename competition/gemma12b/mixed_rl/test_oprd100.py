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
    args.exclude_zero_of_eight = False
    oprd100.run(args)
    unfiltered = json.loads(capsys.readouterr().out)
    assert Path(unfiltered["run_dir"]) == tmp_path / "inkling-e4b-oprd100-16x8"
    assert not unfiltered["exclude_zero_of_eight"]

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


@pytest.mark.parametrize("model", oprd100.E4B_STUDENT_MODELS)
def test_no_swe_draw_and_last_pass_recipe(tmp_path, monkeypatch, capsys, model):
    oprd100.run(Namespace(command="plan", run_dir=None, student_model=model, no_swe=True, last_pass_backprop=True))
    plan = json.loads(capsys.readouterr().out)
    quotas = dict.fromkeys(pool.NON_SWE_DOMAINS, 8)
    assert plan["domain_counts"] == quotas
    assert plan["depth_counts"] == {"1": 20, "2": 6, "3": 6}
    assert plan["loop_backprop_passes"] == 1
    assert plan["recovery_interval"] == 5 and plan["evaluation_panel"] == "half"
    assert plan["run_dir"].endswith("-no-swe-last-pass") and plan["recipe"].endswith("-no-swe-last-pass")
    assert plan["exclude_zero_of_eight"] and not plan["verified_swe_only"]
    command = updater_command(
        Path("round"), Path("student"), Path("next"), 1, student_model=model, last_pass_backprop=True
    )
    assert "--last-pass-backprop" in command and "--full-loop-backprop" not in command

    rows = [{"id": f"{d}-{i}", "domain": d} for d in ("software", *pool.NON_SWE_DOMAINS) for i in range(9)]
    excluded = {f"{d}-0" for d in pool.NON_SWE_DOMAINS}
    scores = Namespace(scores={r["id"]: 0.5 for r in rows}, excluded=excluded, sha256="scores")
    labels = oprd100.RouteLabels.from_levels(rows, {r["id"]: "medium" for r in rows})
    monkeypatch.setattr(oprd100, "catalog", lambda key: (key, rows))
    monkeypatch.setattr(oprd100, "policy_revision", lambda _: "policy")
    monkeypatch.setattr(oprd100, "actor_rows", lambda *_: [])
    monkeypatch.setattr(oprd100.RouteLabels, "load", lambda *_, **__: labels)
    monkeypatch.setattr(oprd100.RoutingScores, "load", lambda *_, **__: scores)
    release_manifest = tmp_path / "release.manifest.json"
    release_manifest.write_text("{}")
    monkeypatch.setattr(oprd100, "release_path", lambda *_: release_manifest)
    state = Namespace(update=0, next_round=0, student=Path(plan["student"]), records={})
    oprd100.draw_next(state, tmp_path, student_model=model, no_swe=True)
    stored = tmp_path / "rounds/round-0/round.json"
    original = stored.read_bytes()
    round_plan = json.loads(original)
    assert Counter(g["domain"] for g in round_plan["groups"]) == quotas
    assert Counter(str(g["loop_num_passes"]) for g in round_plan["groups"]) == plan["depth_counts"]
    assert {g["id"] for g in round_plan["groups"]} == {r["id"] for r in rows if r["domain"] in quotas} - excluded
    assert all(len(g["rollouts"]) == 8 for g in round_plan["groups"])
    oprd100.draw_next(state, tmp_path, student_model=model, no_swe=True)
    assert stored.read_bytes() == original
    with pytest.raises(ValueError, match="different domain set"):
        oprd100.draw_next(state, tmp_path, student_model=model)


@pytest.mark.parametrize("student_model", oprd100.E4B_STUDENT_MODELS)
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

    state.update = 100
    with pytest.raises(ValueError, match="100-update run is complete"):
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


def publish_evaluation(cli):
    assert Path(cli[0]) == oprd100.TRAINING_RUNTIME / "bin/python"
    assert "--baseline" not in cli and "--baseline-cache" not in cli
    candidate = Path(cli[cli.index("--checkpoint") + 1]).resolve()
    output = Path(cli[cli.index("--output") + 1])
    depth_index = cli.index("--depths") + 1
    assert cli[depth_index : depth_index + 3] == ["1", "2", "3"]
    assert "--half-panel" in cli
    output.mkdir(exist_ok=True)
    (output / "plan.json").write_text(
        json.dumps(
            {
                "checkpoints": {"candidate": str(candidate)},
                "depths": [1, 2, 3],
                "panel": "half",
            }
        )
    )
    (output / "summary.json").write_text("{}")


def test_step20_evaluation_retries_without_repeating_the_optimizer(tmp_path, monkeypatch):
    with oprd100.checkpoint_run(tmp_path, STUDENT, oprd100.RECIPE) as checkpoints:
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
            publish_evaluation(cli)

    monkeypatch.setattr(oprd100.subprocess, "run", subprocess_run)
    args = Namespace(command="update", run_dir=tmp_path, round_index=19)
    with pytest.raises(RuntimeError, match="interrupted evaluation"):
        oprd100.run(args)
    oprd100.run(args)
    oprd100.run(args)
    assert updates == [tmp_path / "checkpoints/update-20"]
    assert evaluations == updates * 2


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
