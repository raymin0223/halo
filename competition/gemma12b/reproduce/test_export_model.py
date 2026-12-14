"""Keep recovery state, private paths and unfinished checkpoints out of inference exports."""

import hashlib
import json

import pytest

from competition.gemma12b.reproduce import export_model as model


@pytest.fixture
def training_run(tmp_path):
    root = tmp_path / "run"
    source = root / "checkpoints/update-50"
    source.mkdir(parents=True)
    for name in model.FILES:
        data = (model.MODULE_ROOT / name).read_bytes() if name in model.MODULES else b"sample"
        (source / name).write_bytes(data)
    config = {"inkling_arch_version": "6.0", "loop_num_passes": 2, "loop_reader_layout": "split_qkv"}
    (source / "config.json").write_text(json.dumps(config | model.DIFFERENTIAL_CONFIG))
    report = {"trainer": "halo-environmental-grpo", "updated": True, "update": 50, "round": 51}
    (source / "oprd_update.json").write_text(json.dumps(report))
    history = root / "checkpoints/history"
    history.mkdir()
    (history / "round-51.json").write_text(json.dumps({"metrics": report, "next_update": 50}))
    (source / "optimizer.pt").write_bytes(b"private")
    header = {
        f"model.language_model.layers.{i}.self_attn.second_pass_projections.lambda_proj.weight": {
            "data_offsets": [i - 6, i - 5],
            "dtype": "U8",
            "shape": [1],
        }
        for i in range(6, 24)
    }
    raw = json.dumps(header).encode()
    (source / "model.safetensors").write_bytes(len(raw).to_bytes(8, "little") + raw + bytes(18))
    return root


def test_export_uses_completed_update_and_exact_allowlist(training_run, tmp_path):
    source = model.verify(training_run, 50)
    target = tmp_path / "export"
    digests = model.export(source, target)
    assert set(digests) == {p.name for p in target.iterdir()} == set(model.FILES)
    for path in target.iterdir():
        assert digests[path.name] == hashlib.sha256((source / path.name).read_bytes()).hexdigest()
    with pytest.raises(FileExistsError):
        model.export(source, target)
    with pytest.raises(ValueError, match="outside"):
        model.export(source, source / "copy")


def test_rejects_missing_or_incomplete_update(training_run):
    with pytest.raises(ValueError, match="completed checkpoint"):
        model.verify(training_run, 40)
    source = model.verify(training_run, 50)
    with (source / "model.safetensors").open("ab") as f:
        f.write(b"unexpected")
    with pytest.raises(ValueError, match="Incomplete"):
        model.verify(training_run, 50)
    record = training_run / "checkpoints/history/round-51.json"
    record.write_text('{"next_update": 49}')
    with pytest.raises(ValueError, match="history"):
        model.verify(training_run, 50)
