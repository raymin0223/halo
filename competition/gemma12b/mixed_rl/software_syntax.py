"""Check syntax errors that prevent a calibrated SWE-smith required test file from starting."""

import hashlib
import json
import re
import shlex
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

PYTHON_PATH = r"(?:[A-Za-z_]\w*/)*[A-Za-z_]\w*\.py"
LOCATION = re.compile(
    rf'^E +File "/testbed/({PYTHON_PATH})", line ([1-9][0-9]*)\n'
    r"E +([^\n]+)\nE +[~^]+\nE +(SyntaxError|IndentationError): ([^\n]+)\n"
    r"(?:\+ /opt/miniconda3/envs/testbed/bin/ninja\n)?\+ : '>>>>> End Test Output'\s*\Z",
    re.MULTILINE,
)


def bootstrap_trace(path):
    if not path.is_file() or path.stat().st_size > 256 * 1024:
        return None
    text = path.read_bytes().decode("utf-8", errors="replace")
    _, marker, output = text.rpartition("\n+ pytest ")
    if marker and len(output) <= 16 * 1024 and LOCATION.search(output):
        return "pytest " + output
    return None


def default_discovery(repo, pin, required, patch, command, conftest):
    if command != "pytest --disable-warnings --color=no --tb=no --verbose" or conftest != "conftest.py":
        return False
    if re.search(r"^(?:diff --git a/conftest\.py |\+\+\+ b/conftest\.py$)", patch, re.MULTILINE):
        return False
    common = set(required)
    for name, sha, resolved in (
        ("negative", hashlib.sha256(b"").hexdigest(), False),
        ("positive", pin.get("positive_diff_sha256"), True),
    ):
        folder = repo.parent / ("logs-" + name)
        native, output = folder / "native-receipt.json", folder / "test_output.txt"
        if not native.is_file() or not output.is_file():
            return False
        record = json.loads(native.read_bytes())
        if (
            record.get("binding") != pin
            or record.get("patch_sha256") != sha
            or record.get("status") != "completed"
            or record["native"].get("resolved") is not resolved
            or record["gate"].get("spec_sha256") != pin["gate_spec_sha256"]
        ):
            return False
        with output.open("rb") as stream:
            if sum(line.rstrip() == ("+ " + command).encode() for line in stream) != 1:
                return False
        seen = record["gate"].get("observed", {})
        common.intersection_update(
            k for k, phases in seen.items() if phases.get("setup") == "passed" and "call" in phases
        )
    return bool(common)


def verified(repo, pin, required, patch, trace):
    if not trace or len(trace) > 16 * 1024 or not trace.startswith("pytest "):
        return False
    source_error = LOCATION.search(trace)
    conftest = re.search(
        r"^ImportError while loading conftest '/testbed/((?:[A-Za-z_]\w*/)*conftest\.py)'\.$", trace, re.MULTILINE
    )
    if not source_error or not conftest:
        return False
    try:
        args = set(shlex.split(trace.splitlines()[0]))
    except ValueError:
        return False
    directory = Path(conftest[1]).parent
    explicit = any(
        node.split("::", 1)[0] in args and Path(node.split("::", 1)[0]).is_relative_to(directory) for node in required
    )
    if not explicit and not default_discovery(repo, pin, required, patch, trace.splitlines()[0], conftest[1]):
        return False
    return verified_source(repo, pin, patch, *source_error.groups())


def reconstructed_python(repo, pin, patch, name, observed_blob):
    """Reconstruct one source file from a pinned preimage and verify the observed postimage."""
    if not re.fullmatch(PYTHON_PATH, name):
        return None
    header = re.search(
        rf"^diff --git a/{re.escape(name)} b/{re.escape(name)}\nindex ([a-f0-9]{{40}})\.\.([a-f0-9]{{40}}) 100644\n",
        patch,
        re.MULTILINE,
    )
    if not header or not repo.is_dir() or (observed_blob is not None and header[2] != observed_blob):
        return None
    git = ["git", "--git-dir=" + str(repo)]
    base = subprocess.run(
        [*git, "rev-parse", "--verify", pin["base_commit"] + ":" + name], capture_output=True, timeout=15
    )
    if base.returncode or base.stdout.decode().strip() != header[1]:
        return None
    size = subprocess.check_output([*git, "cat-file", "-s", header[1]], timeout=15)
    if int(size) > 2 * 1024**2:
        return None
    original = subprocess.check_output([*git, "cat-file", "blob", header[1]], timeout=15)
    # Reconstruct only the reported module in a clean directory. No candidate code is executed.
    with TemporaryDirectory() as temp:
        module = Path(temp) / name
        module.parent.mkdir(parents=True, exist_ok=True)
        module.write_bytes(original)
        applied = subprocess.run(
            ["git", "apply", "--no-index", "--whitespace=nowarn", "--include=" + name, "-"],
            cwd=temp,
            input=patch.encode(),
            capture_output=True,
            timeout=15,
        )
        if applied.returncode or module.is_symlink() or not module.is_file() or module.stat().st_size > 2 * 1024**2:
            return None
        changed = module.read_bytes()
    if hashlib.sha1(f"blob {len(changed)}\0".encode() + changed).hexdigest() != header[2]:
        return None
    return original, changed


def verified_source(repo, pin, patch, name, number, line, kind, reason, *, observed_blob=None):
    sources = reconstructed_python(repo, pin, patch, name, observed_blob)
    if sources is None:
        return False
    original, changed = sources
    try:
        compile(original, name, "exec", dont_inherit=True)
    except (SyntaxError, ValueError):
        return False
    try:
        compile(changed, name, "exec", dont_inherit=True)
    except SyntaxError as exc:
        if (type(exc).__name__, exc.lineno, exc.msg) != (kind, int(number), reason):
            return False
        return observed_blob is not None or (exc.text or "").strip() == line.strip()
    except ValueError:
        return False
    return False
