"""Exercise rolling OPRD recovery, milestone retention and interrupted publication."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers.utils.hub import get_checkpoint_shard_files

from competition.gemma12b.mixed_rl.oprd_checkpoints import checkpoint_run
from competition.gemma12b.native_e4b import preserve_stock_e4b_shared_kv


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


def test_stock_e4b_save_carries_shared_kv_placeholders(tmp_path):
    base, trained = tmp_path / "base", tmp_path / "trained"
    base.mkdir()
    trained.mkdir()
    (trained / "config.json").write_text(
        json.dumps({"text_config": {"num_hidden_layers": 2, "num_kv_shared_layers": 1}})
    )
    prefix = "model.language_model.layers.1.self_attn."
    unused = {f"{prefix}{name}.weight": torch.arange(2) for name in ("k_proj", "v_proj", "k_norm")}
    active = f"{prefix}q_proj.weight"
    save_file({active: torch.zeros(2), **unused}, base / "model.safetensors")
    save_file({active: torch.ones(2)}, trained / "model.safetensors")

    preserve_stock_e4b_shared_kv(base, trained)
    index = trained / "model.safetensors.index.json"
    shards, metadata = get_checkpoint_shard_files(str(trained), str(index))
    weights = {key: tensor for shard in shards for key, tensor in load_file(shard).items()}
    assert set(metadata["all_checkpoint_keys"]) == weights.keys() == {active, *unused}
    assert torch.equal(weights[active], torch.ones(2))
    assert all(torch.equal(weights[key], value) for key, value in unused.items())
    original = index.read_bytes()
    preserve_stock_e4b_shared_kv(base, trained)
    assert index.read_bytes() == original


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


@pytest.mark.parametrize("archive_model_every", [None, 10])
def test_evaluation_retention_survives_reopen_without_rolling_recovery(tmp_path, archive_model_every):
    base, run_dir = tmp_path / "base", tmp_path / "run"
    evaluated = set()
    retention = {"recovery_interval": 5, "milestone_evaluated": evaluated.__contains__}
    with checkpoint_run(
        run_dir, base, "four-domains", keep_eval_checkpoints=True, archive_model_every=archive_model_every, **retention
    ) as run:
        first = manifest(0)
        publish(run.begin_round(first), 1, first)
        run.finish_round()

    with checkpoint_run(run_dir, base, "four-domains", **retention) as run:
        for update in range(2, 101):
            m = manifest(update - 1)
            publish(run.begin_round(m), update, m)
            run.finish_round()
            if update % 20 == 0:
                evaluated.add(update)
            full = set(range(20, update + 1, 20)) | {update}
            kept = set(range(archive_model_every or 20, update + 1, archive_model_every or 20)) | {update}
            assert {int(p.name.split("-")[1]) for p in run.root.glob("update-*")} == kept
            for checkpoint in kept:
                assert (run.path(checkpoint) / "model.safetensors").is_file()
                assert (run.path(checkpoint) / "optimizer.pt").is_file() == (checkpoint in full)


def test_latest_optimizer_only_overrides_previous_evaluation_retention(tmp_path):
    base, run_dir = tmp_path / "base", tmp_path / "run"
    with checkpoint_run(run_dir, base, "four-domains", keep_eval_checkpoints=True, archive_model_every=10) as run:
        for update in range(1, 22):
            m = manifest(update - 1)
            publish(run.begin_round(m), update, m)
            run.finish_round()
        assert (run.path(20) / "optimizer.pt").is_file()

    with checkpoint_run(run_dir, base, "four-domains", latest_optimizer_only=True) as run:
        assert (run.path(21) / "optimizer.pt").is_file()
        assert not (run.path(20) / "optimizer.pt").exists()

    with checkpoint_run(run_dir, base, "four-domains") as run:
        m = manifest(21)
        publish(run.begin_round(m), 22, m)
        run.finish_round()
        assert {p.name for p in run.root.glob("update-*")} == {"update-10", "update-20", "update-22"}
        assert all((run.path(step) / "model.safetensors").is_file() for step in (10, 20, 22))
        assert list(run.root.glob("update-*/optimizer.pt")) == [run.path(22) / "optimizer.pt"]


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
