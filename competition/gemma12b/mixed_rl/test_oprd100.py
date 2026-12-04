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


@pytest.mark.parametrize("n", [1, 20, 45, 100])
def test_updater_uses_cross_model_reference_and_full_gradients(n):
    cli = updater_command(Path("round"), STUDENT, Path("next"), n)

    def value(flag):
        return cli[cli.index(flag) + 1]

    assert Path(value("--teacher")) == TEACHER
    assert Path(value("--reference")) == REFERENCE
    assert value("--support-top-k") == "100"
    assert "--require-full-sampling" in cli
    assert "--full-loop-backprop" in cli
    assert float(value("--lr")) == schedule(n)["lr"]
    assert float(value("--strength")) == schedule(n)["lambda_plus"]
    assert float(value("--negative-scale")) == 0.0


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
