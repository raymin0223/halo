"""Regression tests for optimizer-update schedules and the round updater's actual arguments."""

import json
from argparse import Namespace
from pathlib import Path

import pytest

from competition.gemma12b.mixed_rl import oprd100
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
    run_dir = tmp_path / "inkling-e4b-oprd75"
    monkeypatch.setattr(oprd100, "E4B_RUN", run_dir)
    assert oprd100.run_settings(None, student_model="e4b") == (run_dir, oprd100.E4B_RECIPE)
    args = Namespace(command="plan", run_dir=None, student_model="e4b")
    oprd100.run(args)
    plan = json.loads(capsys.readouterr().out)
    assert Path(plan["run_dir"]) == run_dir
    assert Path(plan["student"]) == oprd100.E4B_STUDENT
    assert Path(plan["teacher"]) == TEACHER
    assert plan["recipe"] == oprd100.E4B_RECIPE
    assert plan["release"] == oprd100.E4B_RELEASE
    assert plan["teacher_reference"] is None
    assert plan["reference_source"] == "student"
    assert plan["guidance_direction"] == "reverse-kl"
    assert (plan["updates"], plan["problems_per_round"], plan["rollouts_per_problem"]) == (75, 16, 8)
    assert plan["rollout_sampling"] == {"thinking": True, "temperature": 1.0, "top_p": 1.0, "top_k": -1}
    assert plan["eval_sampling"] == {"thinking": True, "temperature": 1.0, "top_p": 0.95, "top_k": 64}

    rates = [schedule(i, student_model="e4b") for i in range(1, 76)]
    assert [row["lr"] for row in rates[:5]] == pytest.approx([2e-7, 4e-7, 6e-7, 8e-7, 1e-6])
    assert {row["lr"] for row in rates[5:]} == {1e-6}
    assert rates[0]["lambda_plus"] == 0.5
    assert rates[43]["lambda_plus"] == pytest.approx(0.5 / 44)
    assert all(row["lambda_plus"] == 0 for row in rates[44:])
    assert all(row["lambda_minus"] == 0 for row in rates)
    with pytest.raises(ValueError, match="through 75"):
        schedule(76, student_model="e4b")

    cli = updater_command(Path("round"), oprd100.E4B_STUDENT, Path("next"), 20, student_model="e4b")
    assert Path(cli[cli.index("--student") + 1]) == oprd100.E4B_STUDENT
    assert Path(cli[cli.index("--teacher") + 1]) == TEACHER
    assert cli[cli.index("--reference-source") + 1] == "student"
    assert cli[cli.index("--guidance-direction") + 1] == "reverse-kl"
    assert cli[cli.index("--support-top-k") + 1] == "100"
    assert float(cli[cli.index("--lr") + 1]) == 1e-6
    assert "--full-loop-backprop" in cli and "--reference" not in cli
    with pytest.raises(ValueError, match="E4B recipe requires"):
        oprd100.run_settings(None, "checkpoint", "logit-delta", student_model="e4b")


def test_e4b_draw_pins_release_and_respects_stored_round(tmp_path, monkeypatch):
    release_choices = []

    def catalog(key):
        release_choices.append(key)
        return key, []

    monkeypatch.setattr(oprd100, "catalog", catalog)
    monkeypatch.setattr(oprd100, "policy_revision", lambda _: "policy")
    monkeypatch.setattr(oprd100, "draw", lambda release, *_: {"release": release})
    monkeypatch.setattr(oprd100, "actor_rows", lambda *_: [])

    state = Namespace(update=0, next_round=0, student=oprd100.E4B_STUDENT)
    oprd100.draw_next(state, tmp_path, student_model="e4b")
    assert release_choices == [oprd100.E4B_RELEASE]
    monkeypatch.setattr(oprd100, "E4B_RELEASE", "advanced")
    oprd100.draw_next(state, tmp_path, student_model="e4b")
    assert release_choices == [release_choices[0]] * 2

    state.next_round = 1
    oprd100.draw_next(state, tmp_path, student_model="e4b")
    assert release_choices[-1] == "advanced"

    state.update = 75
    with pytest.raises(ValueError, match="75-update run is complete"):
        oprd100.draw_next(state, tmp_path, student_model="e4b")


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
            evaluations.append(path)
            if len(evaluations) == 1:
                raise RuntimeError("interrupted evaluation")
            output = Path(cli[cli.index("--output") + 1])
            output.mkdir()
            (output / "summary.json").write_text("{}")

    monkeypatch.setattr(oprd100.subprocess, "run", subprocess_run)
    args = Namespace(command="update", run_dir=tmp_path, round_index=19)
    with pytest.raises(RuntimeError, match="interrupted evaluation"):
        oprd100.run(args)
    oprd100.run(args)
    oprd100.run(args)
    assert updates == [tmp_path / "checkpoints/update-20"]
    assert evaluations == updates * 2
