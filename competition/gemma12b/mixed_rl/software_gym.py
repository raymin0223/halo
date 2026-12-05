"""Prepare and score retained SWE-Gym maintenance issues with the authors' pinned harness."""

# Native plugins and their incompatible SWE harnesses are imported only in their isolated worker.
# ruff: noqa: PLC0415

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import uuid
from pathlib import Path
from tempfile import NamedTemporaryFile
from unittest.mock import patch

from competition.gemma12b.mixed_rl import software_evidence, software_syntax
from competition.gemma12b.mixed_rl.software_reward import FIXTURE, ROOT, control_directory, digest, grading_binding

POOL = ROOT / "private_record/phase1/mixed-rl/software"
HREV = "242429c188fcfd06aad13fce9a54d450470bf0ac"
HARN = ROOT / "private_record/sources/swe_gym_harness" / ("SWE-Bench-Fork-" + HREV)
CRANE = FIXTURE / "bin/crane"
REGISTRY = re.compile(r"[a-zA-Z0-9_.-]+__[a-zA-Z0-9_.-]+-\d+")
MYPY_TYPEDDICT_CASE = ("python__mypy-13963", "40d04a5af0b658ae5ef6181c7f3d89a984fe3547")
MYPY_TYPEDDICT_NODE = (
    "mypy/test/testcheck.py::TypeCheckSuite::check-typeddict.test::testCannotCreateTypedDictWithDecoratedFunction"
)


def directory(iid):
    if not REGISTRY.fullmatch(iid):
        raise ValueError("Invalid Gym instance ID")
    return POOL / "gym-fixtures" / iid


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(iid):
    """Fetch by immutable OCI digest; only previously admitted, non-quarantined issues can be staged."""
    import fcntl

    import pyarrow.parquet as pq

    selected = next(
        (
            task
            for line in (POOL / "tasks.jsonl").open()
            if (task := json.loads(line))["id"] == iid and task["source"] == "swe_gym"
        ),
        None,
    )
    if not selected:
        raise ValueError("Issue is outside the eligible SWE-Gym pool")
    env = selected["env"]
    dest = directory(iid)
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "prepare.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ready = dest / "binding.json"
        if ready.exists():
            source(iid)
            return
        path = ROOT / "private_record/sources" / env["source_file"]
        row = pq.read_table(path).slice(env["source_row"], 1).to_pylist()[0]
        if (
            row["instance_id"] != iid
            or row["base_commit"] != env["base_commit"]
            or row["problem_statement"].strip() != selected["prompt"]
        ):
            raise ValueError("Gym source row changed")
        img = "xingyaoww/sweb.eval.x86_64." + iid.lower().replace("__", "_s_")
        manifest = subprocess.check_output([str(CRANE), "digest", img + ":latest"], text=True).strip()
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", manifest):
            raise ValueError("Expected immutable OCI digest")
        ref = img + "@" + manifest
        config = json.loads(subprocess.check_output([str(CRANE), "config", ref]))
        with NamedTemporaryFile(dir=dest, prefix="image-", suffix=".tar", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            subprocess.run([str(CRANE), "pull", ref, str(tmp_path)], check=True, timeout=1800)
            tmp_path.replace(dest / "image.tar")
        finally:
            tmp_path.unlink(missing_ok=True)
        (dest / "fixture.json").write_text(json.dumps(row, default=str) + "\n")
        (dest / "positive.diff").write_text(row["patch"])
        (dest / "empty.diff").write_text("")
        pin = {
            "instance_id": iid,
            "dataset_revision": env["dataset_revision"],
            "source": "swe_gym",
            "base_commit": row["base_commit"],
            "harness_revision": HREV,
            "image": img,
            "image_digest": manifest,
            "rootfs_diff_ids": config["rootfs"]["diff_ids"],
            "fixture_sha256": file_hash(dest / "fixture.json"),
            "positive_diff_sha256": digest(row["patch"].encode()),
        }
        final = dest / "binding.tmp"
        final.write_text(json.dumps(pin, indent=2) + "\n")
        final.replace(ready)


def source(iid):
    dest = directory(iid)
    raw = (dest / "fixture.json").read_bytes()
    pin = json.loads((dest / "binding.json").read_bytes())
    if pin["instance_id"] != iid or pin["harness_revision"] != HREV or digest(raw) != pin["fixture_sha256"]:
        raise ValueError("Invalid prepared Gym source")
    return json.loads(raw), pin


def tests(row, key):
    ids = row[key]
    return json.loads(ids) if isinstance(ids, str) else ids


def gate_spec(row):
    return json.dumps(
        {"fail_to_pass": tests(row, "FAIL_TO_PASS"), "pass_to_pass": tests(row, "PASS_TO_PASS")}
    ).encode()


def mypy_typeddict_case(row):
    return (row["instance_id"], row["base_commit"]) == MYPY_TYPEDDICT_CASE and tests(row, "FAIL_TO_PASS") == [
        MYPY_TYPEDDICT_NODE
    ]


def observed_mypy_internal_failure(text):
    """Match the pinned mypy regression from the required test's own pytest failure block."""
    block = re.search(r"(?ms)^_+ testCannotCreateTypedDictWithDecoratedFunction _+\n(.*?)(?=^_+ |^=+ |\Z)", text)
    if block is None:
        return False
    failure = block[1]
    return (
        "\nSystemExit: 2\n" in failure
        and '\n  File "/testbed/mypy/messages.py",' in failure
        and "\nAssertionError: fallback can't be filled out until semanal\n" in failure
        and re.search(r'(?m)^  File "/testbed/mypy/nodes\.py", line \d+, in __getattribute__$', failure) is not None
        and re.search(r"(?m)^main:\d+: error: INTERNAL ERROR -- ", failure) is not None
    )


def reuse_pandas_extensions(commands, row, model_patch):
    """Use the image's native extensions for Python-only edits to its exact pandas checkout."""
    install = "python -m pip install -ve . --no-build-isolation -Ceditable-verbose=true"
    if row["repo"].lower() != "pandas-dev/pandas" or not re.fullmatch(r"[0-9a-f]{40}", row["base_commit"]):
        return commands
    if model_patch:
        if re.search(rb"(?m)^(rename|copy) (from|to) ", model_patch):
            return commands
        result = subprocess.run(
            ["git", "apply", "--numstat", "-z", "--no-index"], input=model_patch, capture_output=True
        )
        records = result.stdout.rstrip(b"\0").split(b"\0")
        new_scripts = set(
            re.findall(
                rb"(?m)^diff --git a/((?:repro(?:duce|duction)?|check|find|explore|test)(?:_[a-zA-Z0-9_]+)*\.py)"
                rb" b/\1\nnew file mode 100644\n",
                model_patch,
            )
        )
        if result.returncode:
            return commands
        for record in records:
            match = re.fullmatch(rb"[0-9]+\t[0-9]+\t([^\t]+)", record)
            if not match or not (
                match[1] in new_scripts
                or re.fullmatch(rb"pandas/(core|tests)/[-./\w]+\.py|doc/[-./\w]+\.rst", match[1])
            ):
                return commands
    # If the stock image lacks a matching in-tree extension, fall back to its original build.
    probe = (
        f'test "$(git rev-parse HEAD)" = {row["base_commit"]} && '
        "python -c 'from pathlib import Path; import pandas, pandas._libs.interval as ext; "
        'root=Path("/testbed/pandas"); assert Path(pandas.__file__).resolve().parent == root; '
        'assert Path(ext.__file__).resolve().parent == root / "_libs"\''
    )
    return [s.replace(install, f"{{ {probe} || {{ {install}; }}; }}") for s in commands]


def verified_collection_syntax(observed, spec_hash, required_failures, patch_text):
    """Recognize a bound official-test collection failure in a candidate's changed Python file."""
    errors = observed.get("collection_syntax_errors", {})
    if (
        observed.get("spec_sha256") != spec_hash
        or observed.get("plugin_sha256") not in software_evidence.SYNTAX_PLUGIN_HASHES
        or observed.get("exitstatus") != 2
        or not errors
        or not any(node.split("::", 1)[0] in errors for node in required_failures)
    ):
        return False
    detail = next(iter(errors.values()))
    source, blob = detail.get("source", ""), detail.get("blob", "")
    if (
        any(error != detail for error in errors.values())
        or detail.get("kind") not in {"SyntaxError", "IndentationError"}
        or not re.fullmatch(software_syntax.PYTHON_PATH, source)
        or not re.fullmatch(r"[a-f0-9]{40}", blob)
    ):
        return False
    # The native report proves application; the trusted observer hashes the file it read.
    # Bind that postimage to a regular, changed Python file in the full-index model diff.
    path = re.escape(source)
    edit = re.search(
        rf"^diff --git a/{path} b/{path}\nindex ([a-f0-9]{{40}})\.\.{blob} 100644\n--- a/{path}\n\+\+\+ b/{path}\n",
        patch_text,
        re.MULTILINE,
    )
    return edit is not None and edit[1] != blob


def verdict(task, evidence):
    row, pin = source(task["id"])
    pin = grading_binding(pin)
    report = evidence["report"]
    patch_digest = digest(evidence["patch"].encode())
    if (
        task["source"] != "swe_gym"
        or task["env"]["dataset_revision"] != pin["dataset_revision"]
        or report["binding"] != pin
        or evidence["patch_sha256"] != patch_digest
        or report["patch_sha256"] != patch_digest
        or report["status"] != "completed"
    ):
        raise ValueError("Gym native receipt binding mismatch")
    native = report["native"]
    if not native["patch_successfully_applied"]:
        raise ValueError("No parseable native evaluation")
    groups = ("FAIL_TO_PASS", "PASS_TO_PASS")
    if native["resolved"] is True:
        for g in groups:
            if native["tests_status"][g]["failure"] or set(native["tests_status"][g]["success"]) != set(tests(row, g)):
                raise ValueError("Incomplete required-test successes")
        return 1.0
    spec_hash = digest(gate_spec(row))
    observed = report.get("actual_failures", {})
    failed = set(report["assertion_failures"]) | software_evidence.failures(observed, spec_hash)
    if (
        report.get("mypy_typeddict_internal_failure") is True
        and mypy_typeddict_case(row)
        and observed.get("spec_sha256") == spec_hash
        and software_evidence.typed_observer(observed.get("plugin_sha256"))
        and observed.get("exitstatus") == 1
        and observed.get("call_failures", {}).get(MYPY_TYPEDDICT_NODE) == "SystemExit"
    ):
        # The required test catches mypy's fatal internal assertion as SystemExit.
        failed.add(MYPY_TYPEDDICT_NODE)
    if native["resolved"] is False:
        required_failures = set().union(
            *(set(tests(row, g)).intersection(native["tests_status"][g]["failure"]) for g in groups)
        )
        if failed & required_failures or verified_collection_syntax(
            observed, spec_hash, required_failures, evidence["patch"]
        ):
            return 0.0
    raise ValueError("No confirmed required assertion failure or complete native pass")


def has_controls(iid):
    dest = control_directory(directory(iid))
    if not (dest / "controls.json").is_file():
        return False
    _, pin = source(iid)
    pin = grading_binding(pin)
    record = json.loads((dest / "controls.json").read_bytes())
    task = {"id": iid, "source": "swe_gym", "env": {"dataset_revision": pin["dataset_revision"]}}
    if record["binding"] != pin:
        return False
    for name, score, expected in (("negative", 0.0, digest(b"")), ("positive", 1.0, pin["positive_diff_sha256"])):
        data = (dest / (name + ".json")).read_bytes()
        receipt = json.loads(data)
        if digest(data) != record[name] or receipt["patch_sha256"] != expected or verdict(task, receipt) != score:
            return False
    return True


def run(iid, model_patch, dest, calibrating=False):
    if not os.environ.get("DOCKER_HOST", "").startswith("unix:///tmp/halo-swe-"):
        raise ValueError("Private guest Docker socket required")
    sys.path.insert(0, str(HARN))
    sys.path.insert(0, str(FIXTURE))
    from swebench.harness import run_evaluation as harness
    from swebench.harness.constants import MAP_REPO_VERSION_TO_SPECS
    from swebench.harness.grading import get_logs_eval
    from swebench.harness.test_spec import TestSpec, make_eval_script_list

    import docker
    from competition.gemma12b.mixed_rl.software_limits import GradingDeadline, bounded_run

    row, pin = source(iid)
    pin = grading_binding(pin)
    if not calibrating and not has_controls(iid):
        raise ValueError("Run negative and positive Gym controls before this policy patch")
    if Path(harness.__file__).resolve().parents[2] != HARN:
        raise ValueError("Wrong SWE-Gym harness import")
    # The prebuilt environment is already installed; retain the stock source-native eval commands.
    commands = make_eval_script_list(
        row,
        MAP_REPO_VERSION_TO_SPECS[row["repo"].lower()][row["version"]],
        "testbed",
        "/testbed",
        row["base_commit"],
        row["test_patch"],
    )
    patch_data = model_patch.read_bytes()
    commands = reuse_pandas_extensions(commands, row, patch_data)
    spec = TestSpec(
        instance_id=iid.lower(),
        repo=row["repo"].lower(),
        version=row["version"],
        arch="x86_64",
        env_script_list=[],
        repo_script_list=[],
        eval_script_list=commands,
        FAIL_TO_PASS=tests(row, "FAIL_TO_PASS"),
        PASS_TO_PASS=tests(row, "PASS_TO_PASS"),
    )
    client = docker.from_env()
    images = [
        image
        for image in client.images.list()
        if image.attrs["RootFS"]["Layers"] == pin["rootfs_diff_ids"]
        and any(tag.startswith(pin["image"] + ":") for tag in image.tags)
    ]
    if len(images) != 1:
        raise ValueError("Expected exact stock Gym environment on the guest")
    run_id = "gym-" + uuid.uuid4().hex
    patch_text = patch_data.decode()
    pred = {"instance_id": spec.instance_id, "model_name_or_path": "policy", "model_patch": patch_text}

    observer = software_evidence.PLUGIN.read_bytes()
    actual = {}
    original_cleanup = harness.cleanup_container
    original_test = harness.exec_run_with_timeout
    source_timeout = 290
    timed_out = False

    def run_test(container, command, timeout):
        nonlocal timed_out
        result = original_test(container, command, timeout)
        timed_out = result[1] is True
        return result

    def cleanup(client, container, *args, **kwargs):
        try:
            if container is not None:
                actual.update(software_evidence.actual(container, digest(observer)))
        finally:
            original_cleanup(client, container, *args, **kwargs)

    def prebuilt(spec, client, run_id, *unused):
        image_env = dict(x.split("=", 1) for x in images[0].attrs["Config"]["Env"] if "=" in x)
        container = client.containers.create(
            images[0].id,
            command="tail -f /dev/null",
            detach=True,
            user="root",
            name=spec.get_instance_container_name(run_id),
            network_mode="none",
            environment={
                "PYTEST_ADDOPTS": image_env.get("PYTEST_ADDOPTS", "") + " -p software_pytest_evidence",
                "PYTHONPATH": "/opt:" + image_env.get("PYTHONPATH", ""),
                "HALO_SWE_GATE_SPEC": "/opt/halo-gym-spec.json",
            },
        )
        assets = software_evidence.archive(
            [
                ("software_pytest_evidence.py", observer),
                ("halo-gym-spec.json", gate_spec(row)),
            ]
        )
        if not container.put_archive("/opt", assets):
            raise RuntimeError("Failed to install the passively observing pytest plugin")
        return container

    def execute(*unused):
        return harness.run_instance(spec, pred, False, False, client, run_id, timeout=source_timeout)

    folder = Path("logs/run_evaluation") / run_id / "policy" / spec.instance_id
    try:
        with (
            patch.object(harness, "build_container", prebuilt),
            patch.object(harness, "cleanup_container", cleanup),
            patch.object(harness, "exec_run_with_timeout", run_test),
        ):
            final = bounded_run(execute, pred, row, run_id, source_seconds=source_timeout)
    except GradingDeadline:
        software_evidence.preserve_case_deadline(run_id, folder, dest.parent / ("logs-" + dest.stem), pin, patch_data)
        raise
    if not final:
        if calibrating or timed_out:
            software_evidence.preserve(
                folder,
                dest.parent / ("logs-" + dest.stem),
                {
                    "status": "timeout" if timed_out else "no_native_report",
                    "source_timeout": source_timeout,
                    "binding": pin,
                    "patch_sha256": digest(patch_text.encode()),
                },
            )
        raise RuntimeError("Gym native harness produced no report")
    text = (folder / "test_output.txt").read_text()
    parsed, ok = get_logs_eval(folder / "test_output.txt")
    if not ok:
        raise RuntimeError("Gym native test output incomplete")
    # Generic pytest negative proof: missing tests and infrastructure exceptions are never treated as failures.
    failures = re.findall(r"(?m)^FAILED\s+(\S+)\s+-\s+(?:AssertionError\b|assert\b)", text)
    failed = [x for x in failures if parsed.get(x) == "FAILED"]
    phash = digest(patch_text.encode())
    report = {
        "binding": pin,
        "patch_sha256": phash,
        "native": final[1][spec.instance_id],
        "status": "completed",
        "assertion_failures": failed,
        "actual_failures": actual,
    }
    if mypy_typeddict_case(row) and observed_mypy_internal_failure(text):
        report["mypy_typeddict_internal_failure"] = True
    if calibrating:
        software_evidence.preserve(folder, dest.parent / ("logs-" + dest.stem), report)
    evidence = {"patch": patch_text, "patch_sha256": phash, "report": report}
    task = {"id": iid, "source": "swe_gym", "env": {"dataset_revision": pin["dataset_revision"]}}
    try:
        raw = verdict(task, evidence)
    except ValueError:
        if not calibrating:
            software_evidence.preserve(folder, dest.parent / ("logs-" + dest.stem), report)
        raise
    tmp = dest.with_name(dest.name + "." + uuid.uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(evidence) + "\n")
    tmp.replace(dest)
    return raw


def controls(iid):
    fixture_dir = directory(iid)
    dest = control_directory(fixture_dir)
    _, pin = source(iid)
    dest.mkdir(exist_ok=True)
    record = {"binding": grading_binding(pin)}
    for name, patch_file, wanted in (("negative", "empty.diff", 0.0), ("positive", "positive.diff", 1.0)):
        receipt = dest / (name + ".json")
        if run(iid, fixture_dir / patch_file, receipt, calibrating=True) != wanted:
            raise ValueError("Unexpected control result")
        record[name] = file_hash(receipt)
    tmp = dest / ("controls-" + uuid.uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(record) + "\n")
    tmp.replace(dest / "controls.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("patch", type=Path, nargs="?")
    parser.add_argument("receipt", type=Path, nargs="?")
    parser.add_argument("--instance", required=True)
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.instance)
    elif args.controls:
        controls(args.instance)
    elif args.patch is not None and args.receipt is not None:
        print(run(args.instance, args.patch, args.receipt))  # noqa: T201
    else:
        parser.error("Pass PATCH RECEIPT, --prepare or --controls")
