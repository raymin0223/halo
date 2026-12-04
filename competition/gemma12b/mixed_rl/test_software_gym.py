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


def test_new_standalone_script_keeps_native_extensions():
    install = "python -m pip install -ve . --no-build-isolation -Ceditable-verbose=true"
    row = {"repo": "pandas-dev/pandas", "base_commit": "d" * 40}
    script = b"diff --git a/reproduce_issue.py b/reproduce_issue.py\nnew file mode 100644\n--- /dev/null\n+++ b/reproduce_issue.py\n@@ -0,0 +1 @@\n+x = 0\n"
    assert reuse_pandas_extensions([install], row, script) != [install]
    for excluded in (b"setup.py", b"conftest.py", b"pandas.py", b"sitecustomize.py"):
        assert reuse_pandas_extensions([install], row, script.replace(b"reproduce_issue.py", excluded)) == [install]
    assert reuse_pandas_extensions([install], row, script.replace(b"100644", b"120000")) == [install]
