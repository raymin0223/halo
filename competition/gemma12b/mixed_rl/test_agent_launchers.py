"""Exercise the real agent launchers without starting a trainer or claiming GPUs."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.fixture
def launch(tmp_path, monkeypatch):
    here = Path(__file__).resolve().parent
    scripts = tmp_path / "competition/gemma12b/mixed_rl"
    scripts.mkdir(parents=True)
    for version in ("v5", "v6"):
        shutil.copy(here / f"run_inkling_e4b_arch_{version}_agent_12_20.sh", scripts)
    # Print argv instead of invoking any Python module, including release preparation.
    python = tmp_path / "private_record/phase1/agent-envs/tau2-venv/bin/python"
    python.parent.mkdir(parents=True)
    python.symlink_to(shutil.which("echo"))
    monkeypatch.delenv("HALO_ROLLOUT_QUEUE", raising=False)

    def run(version, *args, **env):
        script = scripts / f"run_inkling_e4b_arch_{version}_agent_12_20.sh"
        result = subprocess.run(
            ["bash", script, *args], cwd=tmp_path, check=True, capture_output=True, text=True, env=os.environ | env
        )
        return result.stdout.split()

    return run


@pytest.mark.parametrize(("version", "anneal"), [("v5", "25"), ("v6", "30")])
def test_agent_recipe_is_consistent_across_commands(launch, version, anneal):
    stop = "43" if version == "v6" else "50"
    online = launch(version)
    plan = launch(version, "--plan")
    evaluate = launch(version, "--evaluate", stop)
    for args in (online, plan, evaluate):
        assert args[args.index("--student-model") + 1] == f"e4b-inkling-arch-{version}"
        assert args[args.index("--oprd-anneal-updates") + 1] == anneal
        assert args[args.index("--lr-warmup-updates") + 1] == "5"
        if version == "v6":
            assert args[args.index("--tasksync-min-one-from-round") + 1] == "19"
        else:
            assert "--tasksync-min-one-from-round" not in args
        start = args.index("--depth-counts") + 1
        assert args[start : start + 3] == ["12", "20", "0"]
    assert online[-2:] == ["--until-update", stop]
    assert "--prioritize-long-two-pass" in online
    assert plan[-3:] == ["plan", "--until-update", stop]
    assert evaluate[-2:] == ["evaluate", stop]
    assert "--rollout-queue" not in plan + evaluate
    assert ("--rollout-queue" in online) == (version == "v6")
    assert ("--rollout-tail-cutoff" in online) == (version == "v6")
    assert "--rollout-tail-cutoff" not in plan + evaluate


def test_v6_worker_matches_optional_training_queue(launch):
    for env in ({}, {"HALO_ROLLOUT_QUEUE": "private_record/phase1/queues/v6-test"}):
        queue = env.get("HALO_ROLLOUT_QUEUE", "private_record/phase1/queues/agent")
        main = launch("v6", **env)
        worker = launch("v6", "--worker", **env)
        assert main[main.index("--rollout-queue") + 1] == queue
        assert worker[-3:] == ["competition.gemma12b.mixed_rl.rollout_worker", "--queue", queue]
    assert "--rollout-queue" not in launch("v6", "--local-only")
    assert "--rollout-tail-cutoff" in launch("v6", "--local-only")
    assert "--tasksync-min-one-from-round" in launch("v6", "--local-only")
    assert launch("v6", "--no-rollout-tail-cutoff")[-3] == "--no-rollout-tail-cutoff"
    override = launch("v6", "--run-dir", "run", "--rollout-queue", "custom")
    assert override.count("--rollout-queue") == 1
    assert override[override.index("--rollout-queue") + 1] == "custom"
    assert "private_record/phase1/queues/agent" not in launch("v6", "--rollout-queue=custom")


def test_replay_worker_and_competition_local_mode(launch):
    assert "--shared-replay" not in launch("v6")
    local = launch("v6", "--local-only", HALO_ROLLOUT_QUEUE="other")
    assert "--rollout-queue" not in local and "--shared-replay" not in local and "other" not in local
    with pytest.raises(subprocess.CalledProcessError):
        launch("v6", "--local-only", "--shared-replay", "offload")
    assert launch("v6", "--replay-worker", "--run-dir", "test", "--once")[-4:] == [
        "competition.gemma12b.mixed_rl.replay_worker",
        "--run-dir",
        "test",
        "--once",
    ]
    assert "--shared-replay" in launch("v6", "--shared-replay", "verify")
