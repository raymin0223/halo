"""Check packaging and restore behavior with synthetic data and no upstream downloads."""

import json
from zipfile import ZipFile

import pytest

from competition.gemma12b import dev_dataset as dev
from competition.gemma12b.reproduce import dataset as ds


def test_standalone_panel_without_v2(tmp_path, monkeypatch):
    path = tmp_path / ds.DEV.name
    data = {"panel": dev.V3_NAME, "rows": {"app": []}}
    path.write_bytes(ds.canonical(data))
    digest = ds.sha(path.read_bytes())
    monkeypatch.setattr(dev, "V3_MANIFEST", path)
    monkeypatch.setattr(dev, "V3_SHA256", digest)
    monkeypatch.setattr(dev, "MANIFEST", tmp_path / "missing")
    assert dev.load(dev.V3_NAME) == (data, digest)
    path.write_bytes(b"{}")
    with pytest.raises(ValueError, match="fingerprint"):
        dev.load(dev.V3_NAME)


def test_merge_preserves_exact_release_bytes(monkeypatch):
    first, second, third = (ds.canonical({"id": x}) + b"\n" for x in "abc")
    expected = first + second + third
    monkeypatch.setattr(ds, "RELEASE", ds.sha(expected))
    assert ds.merge_rows(first + third, second) == expected
    with pytest.raises(ValueError, match="SHA-256"):
        ds.merge_rows(first, second)


def test_eval_only_needs_no_train_payload_and_checks_before_decryption(tmp_path, monkeypatch):
    panel = b'{"panel":"dev-v3.0"}'
    digest = ds.sha(panel)
    monkeypatch.setattr(dev, "V3_SHA256", digest)
    folder, stage = tmp_path / "package", tmp_path / "stage"
    ds.save(folder / ds.EVAL_BUNDLE, b"bundle")
    info = {"release": ds.RELEASE, "dev": digest, "files": {ds.EVAL_BUNDLE: ds.sha(b"bundle")}}
    ds.save(folder / "manifest.json", json.dumps(info).encode())
    monkeypatch.setattr(ds, "read_bundle", lambda path, names: {ds.DEV.name: panel})
    ds.unpack(folder, stage, eval_only=True)
    assert (stage / ds.DEV).read_bytes() == panel
    assert not (stage / ds.RL).exists()
    (folder / ds.EVAL_BUNDLE).write_bytes(b"other")
    with pytest.raises(ValueError, match="SHA-256"):
        ds.unpack(folder, tmp_path / "new", eval_only=True)
    info["release"] = "other"
    (folder / "manifest.json").write_text(json.dumps(info))
    with pytest.raises(ValueError, match="version"):
        ds.unpack(folder, tmp_path / "new", eval_only=True)


def test_install_checks_existing_files_before_any_changes(tmp_path):
    stage, root = tmp_path / "stage", tmp_path / "out"
    ds.save(stage / "a/file", b"first")
    ds.save(stage / "b", b"second")
    ds.save(root / "b", b"original")
    with pytest.raises(ValueError, match="overwrite"):
        ds.install(stage, root)
    assert not (root / "a").exists()
    assert (root / "b").read_bytes() == b"original"
    (root / "b").unlink()
    ds.install(stage, root)
    ds.install(stage, root)
    assert (root / "a/file").read_bytes() == b"first"


def test_fixture_inventory_controls_paths_and_file_bytes(tmp_path, monkeypatch):
    inventory = ds.canonical({"a/empty/": None, "b": ds.sha(b"safe")})
    monkeypatch.setattr(ds, "FIXTURE_TREE_SHA", ds.sha(inventory))
    for case in ("ok", "wrong-file", "wrong-tree"):
        archive = tmp_path / f"{case}.zip"
        with ZipFile(archive, "x") as z:
            z.writestr("inventory.json", b"{}" if case == "wrong-tree" else inventory)
            z.writestr("b", b"wrong" if case == "wrong-file" else b"safe")
            z.writestr("unlisted", b"unused")
        root = tmp_path / case
        if case == "ok":
            ds.restore_fixtures(archive, root)
            assert (root / "a/empty").is_dir()
            assert (root / "b").read_bytes() == b"safe"
            assert not (root / "unlisted").exists()
        else:
            with pytest.raises(ValueError, match="SHA-256"):
                ds.restore_fixtures(archive, root)
