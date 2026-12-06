"""Exercise rolling OPRD recovery, milestone retention and interrupted publication."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from competition.gemma12b.mixed_rl.oprd_checkpoints import checkpoint_run


def manifest(step):
    return {"step": step, "policy": f"policy-{step}", "groups": [{"seed": step}]}


def publish(path, number, m, *, module="modeling_looped_gemma"):
    path.mkdir()
    for f in (
        "optimizer.pt",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "processor_config.json",
        "loop_readers.py",
        f"{module}.py",
    ):
        (path / f).write_text("fixture")
    (path / "config.json").write_text(json.dumps({"auto_map": {"AutoModelForImageTextToText": f"{module}.Model"}}))
    (path / "oprd_update.json").write_text(
        json.dumps({"updated": True, "round": m["step"], "update": number, "policy": m["policy"], "loss": 0.25})
    )


def test_publishes_e4b_checkpoint(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    m = manifest(0)
    with checkpoint_run(tmp_path / "run", base, "recipe") as run:
        output = run.begin_round(m)
        publish(output, 1, m, module="modeling_looped_e4b")
        run.finish_round()
        assert run.student == output


def test_100_steps_and_one_skipped_round(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    run_dir = tmp_path / "run"
    with checkpoint_run(run_dir, base, "recipe") as run:
        run.begin_round(manifest(0))
        run.finish_round()
        assert run.student == base and run.next_round == 1
        for n in range(1, 101):
            m = manifest(n)
            assert run.next_round == n
            target = run.begin_round(m)
            publish(target, n, m)
            run.finish_round()
            expected = set(range(20, n + 1, 20)) | {n}
            if n >= 2:
                expected.add(n // 2 * 2)
            assert sorted(p.name for p in run.root.glob("update-*")) == sorted(f"update-{k}" for k in expected)
    with checkpoint_run(run_dir, base, "recipe") as resumed:
        assert resumed.update == 100 and resumed.next_round == 101
        assert resumed.student == resumed.path(100)
        assert len(resumed.records) == 101
        assert resumed.records[87]["metrics"]["loss"] == 0.25
        assert resumed.begin_round(manifest(75)) is None
        assert resumed.begin_round(manifest(0)) is None
        with pytest.raises(ValueError, match="different manifest"):
            resumed.begin_round({**manifest(75), "groups": []})
    assert base.is_dir()


def test_five_step_recovery_retires_milestones_after_evaluation(tmp_path):
    base, run_dir = tmp_path / "base", tmp_path / "run"
    evaluated = set()
    with checkpoint_run(
        run_dir, base, "four-domains", recovery_interval=5, milestone_evaluated=evaluated.__contains__
    ) as run:
        for update in range(1, 27):
            m = manifest(update - 1)
            publish(run.begin_round(m), update, m)
            run.finish_round()
            keep = {update}
            if update >= 5:
                keep.add(update // 5 * 5)
            if 20 <= update <= 25:
                keep.add(20)
            assert {int(p.name.split("-")[1]) for p in run.root.glob("update-*")} == keep
            if update == 25:
                evaluated.add(20)


def test_publish_and_recover_across_two_crash_points(tmp_path):
    base, run_dir = tmp_path / "base", tmp_path / "run"
    m = manifest(0)
    with checkpoint_run(run_dir, base, "recipe") as run:
        p = run.begin_round(m)
    with checkpoint_run(run_dir, base, "recipe") as run:
        with pytest.raises(ValueError, match="pending"):
            run.begin_round({**m, "groups": []})
        assert run.begin_round(m) == p
        publish(p, 1, m)
        # A complete updater output exists, but the process died before recording it.
    with checkpoint_run(run_dir, base, "recipe") as run:
        assert run.student == p and run.begin_round(m) is None
        output = run.begin_round(manifest(1))
        publish(output, 2, manifest(1))
        (output / "optimizer.pt").unlink()
    with pytest.raises(ValueError, match="Incomplete"), checkpoint_run(run_dir, base, "recipe"):
        pass
    assert p.is_dir() and not (run_dir / "checkpoints/history/round-1.json").exists()


def test_unowned_checkpoints_are_protected(tmp_path):
    base, run_dir = tmp_path / "base", tmp_path / "run"
    with checkpoint_run(run_dir, base, "recipe") as run:
        m = manifest(0)
        first = run.begin_round(m)
        publish(first, 1, m)
        run.finish_round()
        (first / ".oprd-owner").write_text("foreign")
        (run.root / "update-99").mkdir()
        second = run.begin_round(manifest(1))
        publish(second, 2, manifest(1))
        with pytest.warns(UserWarning, match="Leaving a modified checkpoint"):
            run.finish_round()
        assert first.is_dir() and second.is_dir() and (run.root / "update-99").is_dir()
    with pytest.raises(ValueError, match="different base or recipe"), checkpoint_run(run_dir, base, "different"):
        pass
    with pytest.raises(ValueError, match="disjoint"), checkpoint_run(base / "nested", base, "recipe"):
        pass


def test_concurrent_identical_round_is_updated_once(tmp_path):
    def apply():
        with checkpoint_run(tmp_path / "run", tmp_path / "base", "recipe") as run:
            p = run.begin_round(manifest(0))
            if p is None:
                return 0
            publish(p, 1, manifest(0))
            run.finish_round()
            return 1

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sum(f.result() for f in [pool.submit(apply), pool.submit(apply)]) == 1
