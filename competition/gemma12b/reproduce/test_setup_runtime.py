"""Offline regression checks for the fresh-clone setup plans."""

import fcntl
import hashlib
from unittest.mock import patch

import pytest

from competition.gemma12b.reproduce import setup_runtime as runtime


@pytest.mark.parametrize("eval_only", [True, False])
def test_dry_run_never_executes(eval_only, capsys):
    with (
        patch.object(runtime, "run", side_effect=AssertionError),
        patch.object(runtime, "prepare_tau", side_effect=AssertionError),
        patch.object(runtime.research, "fetch_checked", side_effect=AssertionError),
        patch.object(runtime.support_assets, "fetch_snapshots", side_effect=AssertionError),
    ):
        runtime.prepare(eval_only, dry_run=True)
    plan = capsys.readouterr().out
    assert "pyarrow==" not in plan
    for component in (
        "setup_appworld.sh",
        "prepare_prompt",
        "setup_serve.sh",
        "agents/research.py setup",
        runtime.support.REV,
        "litellm==1.112.1",
        "pillow==13.0.0",
        "gemma-4-E4B-it",
        "gemma-4-12B-it",
    ):
        assert component in plan
    for model in runtime.model_sources(eval_only):
        assert model["revision"] in plan
        assert {"generation_config.json", "chat_template.jinja", "tokenizer.json", "config.json"} <= model[
            "files"
        ].keys()
        for name in model["files"]:
            assert name in plan
    for component in (
        "setup_gpu.sh",
        "app-requirements.txt",
        "AReaL-tau2-data",
        "gemma-4-31B-it",
        "convert.py --model e4b --inkling-arch-version 6.0 --seed 42",
    ):
        assert (component in plan) != eval_only
    assert "setup_support.sh" not in plan


def test_model_metadata_digest_and_fast_weight_check(tmp_path):
    path = tmp_path / "config.json"
    path.write_bytes(b"abc")
    blob = {"bytes": 3, "git_blob": hashlib.sha1(b"blob 3\0abc").hexdigest()}
    runtime.verify_file(path, blob, verify_weights=False)
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="Digest mismatch"):
        runtime.verify_file(path, blob, verify_weights=False)

    weight = tmp_path / "model.safetensors"
    spec = {"bytes": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}
    weight.write_bytes(b"abc")
    runtime.verify_file(weight, spec, verify_weights=True)
    weight.write_bytes(b"bad")
    runtime.verify_file(weight, spec, verify_weights=False)
    with pytest.raises(ValueError, match="Digest mismatch"):
        runtime.verify_file(weight, spec, verify_weights=True)
    weight.write_bytes(b"")
    with pytest.raises(ValueError, match="byte count"):
        runtime.verify_file(weight, spec, verify_weights=False)


def test_setup_rejects_live_training_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "MIXED", tmp_path)
    monkeypatch.setattr(runtime, "STORE", tmp_path)
    target = tmp_path / "run"
    target.mkdir()
    with (target / ".online.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(RuntimeError, match="Online training is active"):
            runtime.check_idle()
    runtime.check_idle()
