"""Inspect launcher commands without running a model or starting workers."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from competition.gemma12b.reproduce.dataset import RELEASE


@pytest.fixture
def launch(tmp_path):
    here = Path(__file__).resolve().parent
    root = tmp_path / "competition/gemma12b"
    mixed = root / "mixed_rl"
    mixed.mkdir(parents=True)
    for version in ("v5", "v6"):
        shutil.copy(here.parent / "mixed_rl" / f"run_inkling_e4b_arch_{version}_agent_12_20.sh", mixed)
    target = root / "reproduce/train.sh"
    target.parent.mkdir()
    shutil.copy(here / "train.sh", target)
    phase = tmp_path / "private_record/phase1"
    python = phase / "agent-envs/tau2-venv/bin/python"
    python.parent.mkdir(parents=True)
    python.symlink_to(shutil.which("echo"))
    releases = phase / "mixed-rl/releases"
    releases.mkdir(parents=True)
    for ext in ("jsonl", "manifest.json", "labels.json", "routing-scores.json"):
        (releases / f"{RELEASE}.{ext}").write_text("test")

    def run(*args):
        proc = subprocess.run(
            ["bash", target, *args, "myrun"], cwd=tmp_path, check=True, text=True, capture_output=True
        )
        return [line.split() for line in proc.stdout.splitlines()]

    return run


def test_local_plan_and_online_settings(launch):
    (plan,) = launch("plan")
    assert plan[-3:] == ["plan", "--until-update", "43"]
    (online,) = launch("local")
    assert "--rollout-queue" not in online and "--shared-replay" not in online
    assert "--rollout-tail-cutoff" in online
    assert online[-2:] == ["--until-update", "43"]
    assert [online[i + 1] for i, a in enumerate(online) if a == "--app-rollout-workers"][-1] == "32"


def test_shared_transition_and_independent_workers(launch, tmp_path):
    queue = tmp_path / "myrun/rollout-queue"
    (worker,) = launch("rollout-worker")
    assert worker[-2:] == ["--queue", str(queue)]
    control = queue / "control.json"
    assert json.loads(control.read_bytes())["allowed_gpus"] == [0, 1, 2, 3]
    control.write_text('{"mode":"paused"}')
    launch("rollout-worker")
    assert json.loads(control.read_bytes())["mode"] == "paused"
    first, rest = launch("shared")
    for args, stop in ((first, "4"), (rest, "43")):
        assert args[args.index("--rollout-queue") + 1] == str(queue)
        assert args.count("--until-update") == 1
        assert args[args.index("--until-update") + 1] == stop
    assert "--shared-replay" not in first
    assert rest[rest.index("--shared-replay") + 1] == "balanced"
    with pytest.raises(subprocess.CalledProcessError):
        launch("replay-worker")
    owner = tmp_path / "myrun/checkpoints/owner.json"
    owner.parent.mkdir()
    owner.write_text("{}")
    (replay,) = launch("replay-worker")
    assert replay[-3:] == ["competition.gemma12b.mixed_rl.replay_worker", "--run-dir", str(tmp_path / "myrun")]


@pytest.mark.parametrize(("flags", "start"), [((), "1"), (("--historical",), "19")])
@pytest.mark.parametrize("mode", ["plan", "local", "shared"])
def test_tasksync_schedule_for_each_plan_and_launch(launch, flags, start, mode):
    for argv in launch(*flags, mode):
        assert "--exclude-zero-of-eight" in argv
        assert argv.count("--tasksync-min-one-from-round") == 1
        assert argv[argv.index("--tasksync-min-one-from-round") + 1] == start


def test_resume_rejects_incompatible_filter(launch, tmp_path):
    path = tmp_path / "myrun/rounds/round-0/round.json"
    path.parent.mkdir(parents=True)
    record = {"step": 0, "routing": {"exclude_zero_of_eight": True}}
    path.write_text(json.dumps(record))
    launch("--historical", "local")
    with pytest.raises(subprocess.CalledProcessError):
        launch("local")
    path.write_text(json.dumps(record | {"tasksync_min_one_from_round": 1}))
    launch("local")
    with pytest.raises(subprocess.CalledProcessError):
        launch("--historical", "shared")
