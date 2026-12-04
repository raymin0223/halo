"""Check when a pinned pandas image can reuse its compiled extensions."""

from competition.gemma12b.mixed_rl.software_gym import reuse_pandas_extensions


def test_pure_python_and_compiled_patches():
    install = "python -m pip install -ve . --no-build-isolation -Ceditable-verbose=true"
    commands = [install, "pytest -rA"]
    row = {"repo": "pandas-dev/pandas", "base_commit": "c" * 40}

    def edit(path):
        return f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-before\n+after\n".encode()

    rewritten = reuse_pandas_extensions(commands, row, edit("pandas/core/indexes/base.py"))
    assert rewritten == reuse_pandas_extensions(commands, row, b"")
    assert "git rev-parse HEAD" in rewritten[0] and install in rewritten[0] and rewritten[1] == commands[1]
    assert reuse_pandas_extensions(commands, row, edit("pandas/_libs/interval.pyx")) == commands
    assert reuse_pandas_extensions(commands, row, b"unparseable") == commands
    rename = b"diff --git a/old b/new\nsimilarity index 100%\nrename from old\nrename to pandas/core/new.py\n"
    assert reuse_pandas_extensions(commands, row, rename) == commands
