"""Exercise the workspace patch exporter against real, local Git repositories."""

import os
import shutil
import subprocess
import zlib

import pytest

from competition.gemma12b.agents import swe_workspace


def _inventory(entries):
    header = (
        b"# Sphinx inventory version 2\n# Project: fixture\n# Version: 1\n"
        b"# The remainder of this file is compressed using zlib.\n"
    )
    body = b"".join(f"pkg.X{i} py:class 1 app/{i}.html -\n".encode() for i in range(entries))
    compressor = zlib.compressobj(1, strategy=zlib.Z_HUFFMAN_ONLY)
    compressed = compressor.compress(body) + compressor.flush()
    assert zlib.decompress(compressed) == body and b"\0" not in compressed
    return header + compressed


def test_native_git_binary_fallback_roundtrip(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    env = {"PATH": os.environ["PATH"], "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1"}

    def git(*args, where=work, data=None):
        return subprocess.run(["git", *args], cwd=where, env=env, input=data, capture_output=True, check=True).stdout

    git("init", "-q")
    (work / ".gitattributes").write_text("forced*.inv diff\n")
    (work / "README").write_text("source\n")
    inventory = work / "nested" / "objects.inv"
    inventory.parent.mkdir()
    inventory.write_bytes(_inventory(4))
    removed = work / "forced old\tname.inv"
    removed.write_bytes(_inventory(4))
    git("add", "-A")
    git("-c", "user.name=fixture", "-c", "user.email=fixture@localhost", "commit", "-qm", "base")

    sink = tmp_path / "apply"
    shutil.copytree(work, sink)
    git("update-index", "--refresh", where=sink)
    original = tmp_path / "protected"
    shutil.copytree(work / ".git", original)
    monkeypatch.setattr(swe_workspace, "TRUSTED_GIT", str(original))
    monkeypatch.setattr(swe_workspace, "GIT", ["git", f"--git-dir={original}", f"--work-tree={work}"])
    box = swe_workspace.Workspace(None, None, "fixture")

    def local_fixture_exec(argv, user, limit):
        assert user == "0:0"
        result = subprocess.run(argv, cwd=work, env=env, capture_output=True, check=False)
        output = result.stdout + result.stderr
        assert len(output) <= limit
        return result.returncode, output

    monkeypatch.setattr(box, "_exec", local_fixture_exec)
    assert box.patch() == ""
    (work / "README").write_text("source\nordinary UTF-8 edit — still readable\n")
    box._staged = False
    plain = box.patch()
    assert plain.encode() == box._git([*swe_workspace.DIFF, "HEAD", "--"])

    inventory.write_bytes(_inventory(5))
    removed.unlink()
    added = work / "forced new\tname.inv"
    added.write_bytes(_inventory(9))
    # The exporter compares to its independently protected base even after agent commits.
    git("add", "-A")
    git("-c", "user.name=fixture", "-c", "user.email=fixture@localhost", "commit", "-qm", "candidate")
    box._staged = False
    box._stage()
    raw = box._git([*swe_workspace.DIFF, "HEAD", "--"])
    with pytest.raises(UnicodeDecodeError):
        raw.decode("utf-8")

    rendered = box.patch()
    assert plain in rendered and rendered.count("GIT binary patch\n") == 3
    assert box.changed_files() == ["README", added.name, removed.name, "nested/objects.inv"]
    assert rendered == box.patch()
    git("apply", "--check", "--index", "-", where=sink, data=rendered.encode())
    git("apply", "--index", "-", where=sink, data=rendered.encode())
    assert git("write-tree", where=sink) == git("write-tree")
    assert (sink / added.name).read_bytes() == added.read_bytes()
    assert (sink / "nested/objects.inv").read_bytes() == _inventory(5)
    assert not (sink / removed.name).exists()
    git("apply", "--reverse", "--index", "-", where=sink, data=rendered.encode())
    assert not git("status", "--porcelain", where=sink)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
