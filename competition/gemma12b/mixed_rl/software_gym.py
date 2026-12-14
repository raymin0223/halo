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
import time
import uuid
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile
from unittest.mock import patch

from competition.gemma12b.mixed_rl import software_evidence, software_offline_data, software_syntax
from competition.gemma12b.mixed_rl.pool import atomic, canonical
from competition.gemma12b.mixed_rl.software_limits import (
    MODIN_PATCH_CPUS_SETUP,
    NATIVE_TEST_SECONDS,
    modin_patch_environment,
    patch_cpus,
)
from competition.gemma12b.mixed_rl.software_reward import FIXTURE, ROOT, control_directory, digest, grading_binding

POOL = ROOT / "private_record/phase1/mixed-rl/software"
HREV = "242429c188fcfd06aad13fce9a54d450470bf0ac"
HARN = ROOT / "private_record/sources/swe_gym_harness" / ("SWE-Bench-Fork-" + HREV)
CRANE = FIXTURE / "bin/crane"
REGISTRY = re.compile(r"[a-zA-Z0-9_.-]+__[a-zA-Z0-9_.-]+-\d+")
PANDAS_EDITABLE_INSTALL = "python -m pip install -ve . --no-build-isolation -Ceditable-verbose=true"
PANDAS_EDITABLE_CASE = ("pandas-dev__pandas-55933", "b2b27afc8a04b071661929d6247777ab8cd1bb84")
PANDAS_MESON_CASES = {
    "pandas-dev__pandas-50056": "80b3feea900e97c8184761c8835cd79fd8bdd465",
    "pandas-dev__pandas-52620": "811610d1ab5c881a72aa907cdde21fa5e42d515f",
    "pandas-dev__pandas-53161": "3827cafb2390824a05bc81d1bcc045c67e27606d",
    "pandas-dev__pandas-53189": "45eb702c2a38216231ba7c02214e7659aa0eb5ef",
    "pandas-dev__pandas-53220": "b033ca94e7ae6e1320c9d65a8163bd0a6049f40a",
    "pandas-dev__pandas-53223": "3cfd8685ee7fddba819932c92884427ee9a78866",
    "pandas-dev__pandas-54372": "e287acc1b80d032a7ee8b0bd195ff34678034b73",
    "pandas-dev__pandas-54997": "8664572fe63dbcb865588d9d564b49a572c3351e",
    "pandas-dev__pandas-55580": "00f10db680c6cf836fad80dda33849081e540230",
    "pandas-dev__pandas-55586": "6f950c1c36eecce7aad3527b20da25943ebb028d",
    "pandas-dev__pandas-55696": "c36e302c7b30bc7945119a77f255d0302307847e",
    "pandas-dev__pandas-55761": "192a4e3e5964dcf991db5225bfc4a468e6ea90ed",
    "pandas-dev__pandas-56149": "a869a73869ba8cc62830fedbfbac138559880602",
    "pandas-dev__pandas-56352": "f2b37958ebe4b1d5775395ae331051a526aa3012",
    "pandas-dev__pandas-56688": "d711b1d2ff9ee2c3faf0e118535d3d6218886a9d",
    "pandas-dev__pandas-56772": "99db9aff1441383e9832ad4ce20e37a1ea3f13c7",
    "pandas-dev__pandas-57439": "b2b1aae329e7fa3913c082aa32cf466ce58a41e2",
    "pandas-dev__pandas-57485": "ab8541ce51b70a8be728e8a15d78f7a5f82b62de",
    "pandas-dev__pandas-57553": "cfe191db8b5e556a5e5995e7aa1305534122f972",
    "pandas-dev__pandas-58084": "41f3c2ecfa19ae7cd3b9eb374773569cefb78b1d",
    "pandas-dev__pandas-58148": "f4232e7cdefcc33afe184891f833aec9c3c9bac2",
    "pandas-dev__pandas-58254": "cf0014ad9f7bfccac3cfb87cb66556825dba0bea",
    "pandas-dev__pandas-58301": "a99fb7d054ee0831f1c00d8bea1b54e383185802",
    "pandas-dev__pandas-58335": "e9b0a3c914088ce1f89cde16c61f61807ccc6730",
    "pandas-dev__pandas-58724": "986074b4901511a4e87a99854fc62f8c24bdbb71",
}
PANDAS_CYTHON_CASES = {
    ("pandas-dev__pandas-53672", "f8ece0e7bddd6d03505ec4ac3a4c786523b60fed"),
    ("pandas-dev__pandas-53681", "af83376640ec7d86cb3166d0e01052dc6648bfdf"),
}
PANDAS_CYTHON_SETUP = "stock-meson-safe-python-path-v1"
PYDANTIC_OFFLINE_CASE = ("pydantic__pydantic-4911", "f55515820a407c5d31c45a7b0307925eecf21f34")
MONAI_GRID_SAMPLE_CASE = ("Project-MONAI__MONAI-7000", "5a644e4edcc37e5c963e52fda6fab4c85b3ff02e")
MONAI_RAND_AFFINE_CASE = ("Project-MONAI__MONAI-6774", "e2fa53b614f1257df6034f6a2e5de288e8d85ba8")
MONAI_GRID_SAMPLE_SETUP = "stock-torch-default-cpu-dispatch-v1"
MYPY_TYPEDDICT_CASE = ("python__mypy-13963", "40d04a5af0b658ae5ef6181c7f3d89a984fe3547")
MYPY_TYPEDDICT_NODE = (
    "mypy/test/testcheck.py::TypeCheckSuite::check-typeddict.test::testCannotCreateTypedDictWithDecoratedFunction"
)
MONAI_NGC_NODE = "tests/ngc_bundle_download.py::TestNgcBundleDownload::test_ngc_download_bundle_1_monai_spleen_ct_segmentation"
MONAI_RUNTIME_FAILURES = {
    ("Project-MONAI__MONAI-3530", "9caa1d0a2d130cd7ac76d101770ab84f03a5f5eb"): (
        "No invertible transforms have been applied",
        "Applied OneOf transform is not invertible",
    ),
    ("Project-MONAI__MONAI-3678", "b4f8ff10ec94f81feb5967cac418d76b53b7adc2"): ("Unknown type: itkMatrixF44",),
    ("Project-MONAI__MONAI-4218", "e093d0b1572f8b5b49265f856955cb63fcd39bad"): (
        "The default implementation of __deepcopy__() for non-wrapper subclasses only works for subclass types "
        "that implement new_empty()",
    ),
    ("Project-MONAI__MONAI-5433", "8b1f0c35326d162d30ebb72827ba06b65065bf3e"): ("Unknown type: itkMatrixF44",),
    ("Project-MONAI__MONAI-6405", "79723cace5dbf3a7e9db55997e51629d08bed0ed"): (
        "Error CropForeground getting the most recently applied invertible transform Pad",
    ),
}
TYPED_LOCAL_FAILURES = {
    ("dask__dask-7056", "b33466099cf6b9b200b6804d542efbc6bc904f30"): ("ComplexWarning", "numpy.ComplexWarning"),
    ("dask__dask-10009", "216c7c9393d8df1014a911eceb797502999e8a51"): ("ComplexWarning", "numpy.ComplexWarning"),
    ("dask__dask-10972", "9c20facdfb5f20e28f0e9259147283f8a7982728"): (
        "UnicodeDecodeError",
        "builtins.UnicodeDecodeError",
    ),
    ("facebookresearch__hydra-892", "7afee0976f7507c3c1b607ebd129d3408b608fa2"): (
        "ConfigCompositionException",
        "hydra.errors.ConfigCompositionException",
    ),
    ("facebookresearch__hydra-1731", "0ccf75f14db36bbedb8659102cc1b4b9bb32b8f2"): (
        "ConfigCompositionException",
        "hydra.errors.ConfigCompositionException",
    ),
    ("iterative__dvc-8251", "c73764156eeea688424bbee669b4279a8bb89b96"): (
        "YAMLValidationError",
        "dvc.utils.strictyaml.YAMLValidationError",
    ),
    ("iterative__dvc-8904", "d1c5fcc1b840ca42ab30f62342dbddf32eed1e15"): (
        "EntryNotFound",
        "dvc.parsing.EntryNotFound",
    ),
    ("pandas-dev__pandas-47794", "6db95e79297a4dcefff53ca151324949b0c956c3"): (
        "OutOfBoundsDatetime",
        "pandas._libs.tslibs.np_datetime.OutOfBoundsDatetime",
    ),
    ("pandas-dev__pandas-48178", "ae47909f030f1ff900888a64b8d12d81a763e14d"): (
        "InvalidIndexError",
        "pandas.errors.InvalidIndexError",
    ),
    ("pandas-dev__pandas-53672", "f8ece0e7bddd6d03505ec4ac3a4c786523b60fed"): (
        "OverflowError",
        "builtins.OverflowError",
    ),
    ("pydantic__pydantic-9287", "77b0e1ccd775c101be28b5dfa56bc36f1eed7eca"): (
        "PydanticUserError",
        "pydantic.errors.PydanticUserError",
    ),
}
RUNTIME_FAILURE_WITNESSES = {
    ("facebookresearch__hydra-677", "5a35cd894234c736d505072f8b1e11147cf9ab02"): (
        r"tests/test_hydra.py::test_cfg_with_package[flags2-mysql\n]",
        "CalledProcessError",
        "hydra_cli_package_option",
    ),
    ("iterative__dvc-10218", "fe008d974848b2241195d9e37afd1a6f2e323c59"): (
        "tests/func/test_import_url.py::test_import_url_to_remote_absolute",
        "FileNotFoundError",
        "dvc_import_gitignore",
    ),
}


def directory(iid):
    if not REGISTRY.fullmatch(iid):
        raise ValueError("Invalid Gym instance ID")
    return POOL / "gym-fixtures" / iid


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pull_image(ref, destination):
    """Retry interrupted transfers of the same pinned image digest."""
    for attempt in range(3):
        command = [str(CRANE), "pull", ref, str(destination)]
        result = subprocess.run(command, stderr=subprocess.PIPE, text=True, check=False, timeout=1800)
        if result.returncode == 0:
            return
        transient = re.search(
            r"stream error: .*INTERNAL_ERROR.*received from peer|unexpected EOF|connection reset", result.stderr, re.I
        )
        if attempt == 2 or not transient:
            raise RuntimeError(f"OCI image pull failed for {ref}: {result.stderr.strip()}")
        destination.unlink(missing_ok=True)
        time.sleep(2**attempt)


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
            _, pin = source(iid)
            if software_offline_data.prepare_gym(dest, pin):
                atomic(ready, (json.dumps(pin, indent=2) + "\n").encode())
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
            pull_image(ref, tmp_path)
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
        software_offline_data.prepare_gym(dest, pin)
        atomic(ready, (json.dumps(pin, indent=2) + "\n").encode())


def source(iid):
    dest = directory(iid)
    raw = (dest / "fixture.json").read_bytes()
    pin = json.loads((dest / "binding.json").read_bytes())
    if pin["instance_id"] != iid or pin["harness_revision"] != HREV or digest(raw) != pin["fixture_sha256"]:
        raise ValueError("Invalid prepared Gym source")
    row = json.loads(raw)
    case = (iid, pin["base_commit"])
    if case == PANDAS_EDITABLE_CASE:
        pin["runtime_setup"] = "stock-meson-editable-extensions-v1"
    elif PANDAS_MESON_CASES.get(iid) == pin["base_commit"]:
        pin["runtime_setup"] = "stock-meson-editable-extensions-v2"
    elif case in PANDAS_CYTHON_CASES:
        pin["runtime_setup"] = PANDAS_CYTHON_SETUP
    elif case == PYDANTIC_OFFLINE_CASE:
        pin["runtime_setup"] = "stock-pydantic-test-dependencies-v1"
    elif case in (MONAI_GRID_SAMPLE_CASE, MONAI_RAND_AFFINE_CASE):
        pin["runtime_setup"] = MONAI_GRID_SAMPLE_SETUP
    elif row.get("repo", "").lower() == "modin-project/modin":
        pin["runtime_setup"] = MODIN_PATCH_CPUS_SETUP
    return row, pin


def container_environment(image_env, pin, *, offline):
    environment = {
        "PYTEST_ADDOPTS": image_env.get("PYTEST_ADDOPTS", "")
        + " -p software_pytest_evidence"
        + (" -p software_pytest_offline" if offline else ""),
        "PYTHONPATH": "/opt:" + image_env.get("PYTHONPATH", ""),
        "HALO_SWE_GATE_SPEC": "/opt/halo-gym-spec.json",
    }
    if pin.get("runtime_setup") == MONAI_GRID_SAMPLE_SETUP:
        environment["ATEN_CPU_CAPABILITY"] = "default"
    if pin.get("runtime_setup") == MODIN_PATCH_CPUS_SETUP:
        environment.update(modin_patch_environment(image_env))
    if pin.get("runtime_setup") == PANDAS_CYTHON_SETUP:
        # Meson runs Python inside pandas/, where an empty path entry can shadow the stdlib io module.
        environment["PYTHONPATH"] = ":".join(part for part in environment["PYTHONPATH"].split(":") if part)
    return environment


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


def observed_monai_runtime_failures(row, text):
    """Find the pinned runtime failure in the required test's own pytest traceback."""
    messages = MONAI_RUNTIME_FAILURES.get((row.get("instance_id"), row.get("base_commit")))
    if messages is None:
        return []
    section = re.search(r"(?ms)^=+ FAILURES =+[ \t]*\r?\n(.*?)(?=^=+ |\Z)", text)
    if section is None:
        return []
    blocks = re.split(r"(?m)^_+ (\S+) _+[ \t]*\r?$", section[1])
    titles = Counter(blocks[1::2])
    expected = re.compile(
        r"(?m)^E[ \t]+RuntimeError: (?:" + "|".join(map(re.escape, messages)) + r")(?=[ \t\r\n.]|\Z)"
    )
    confirmed = {
        title
        for title, traceback in zip(blocks[1::2], blocks[2::2], strict=True)
        if titles[title] == 1 and expected.search(traceback)
    }
    return [node for node in tests(row, "FAIL_TO_PASS") if node.partition("::")[2].replace("::", ".") in confirmed]


def observed_monai_ngc_wrong_path(text):
    """Confirm the bundle was verified under the prefix-free path before the failing load."""
    title = re.escape(MONAI_NGC_NODE.partition("::")[2].replace("::", "."))
    block = re.search(rf"(?ms)^_+ {title} _+[ \t]*\n(.*?)(?=^_+ \S+ _+[ \t]*$|^=+ |\Z)", text)
    if block is None:
        return False
    failure = block[1]
    missing = re.search(
        r"(?m)^E[ \t]+FileNotFoundError: \[Errno 2\] No such file or directory: "
        r"'(/tmp/tmp[\w-]+)/monai_spleen_ct_segmentation/models/model\.pt'$",
        failure,
    )
    return (
        missing is not None
        and f" - INFO - Writing into directory: {missing[1]}/spleen_ct_segmentation." in failure
        and " - INFO - Verified 'model.pt', md5: b418a2dc8672ce2fd98dc255036e7a3d." in failure
    )


def reuse_pandas_extensions(commands, row, model_patch):
    """Use the image's native extensions for Python-only edits to its exact pandas checkout."""
    if row["repo"].lower() != "pandas-dev/pandas" or not re.fullmatch(r"[0-9a-f]{40}", row["base_commit"]):
        return commands
    bound_meson = PANDAS_MESON_CASES.get(row.get("instance_id")) == row["base_commit"]
    python_packages = rb"core|tests|io|plotting" if bound_meson else rb"core|tests"
    python_edits = rb"pandas/(" + python_packages + rb")/[-./\w]+\.py|doc/[-./\w]+\.rst"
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
            if not match or not (match[1] in new_scripts or re.fullmatch(python_edits, match[1])):
                return commands
    # The pinned Meson image stores its own editable extensions in the checkout's build tree.
    extension_check = 'assert extension == root / "_libs"'
    if bound_meson or (row.get("instance_id"), row["base_commit"]) == PANDAS_EDITABLE_CASE:
        extension_check += (
            ' or (extension.is_relative_to(root.parent / "build") and extension.parts[-2:] == ("pandas", "_libs"))'
        )
    probe = (
        f'test "$(git rev-parse HEAD)" = {row["base_commit"]} && '
        "python -c 'from pathlib import Path; import pandas, pandas._libs.interval as ext; "
        'root=Path("/testbed/pandas"); assert Path(pandas.__file__).resolve().parent == root, pandas.__file__; '
        'extension=Path(ext.__file__).resolve().parent; '
        f"{extension_check}, extension'"
    )
    install = PANDAS_EDITABLE_INSTALL
    return [s.replace(install, f"{{ {probe} || {{ {install}; }}; }}") for s in commands]


def use_preinstalled_pydantic(commands, row):
    if (row["instance_id"], row["base_commit"]) != PYDANTIC_OFFLINE_CASE:
        return commands
    install = 'export PATH="$HOME/.local/bin:$PATH"; pdm add pre-commit; make install;'
    if commands.count(install) != 1:
        raise ValueError("Unexpected setup command for the pinned Pydantic fixture")
    check = (
        f'test "$(git rev-parse HEAD)" = {row["base_commit"]} && '
        "python -c 'from importlib.metadata import version; from importlib.util import find_spec; from pathlib import Path; "
        "import pydantic_core, pytest; "
        'assert Path(find_spec("pydantic").origin).resolve().parent == Path("/testbed/pydantic"); '
        'assert version("pydantic-core") == "0.7.1"\''
    )
    return [f"{{ {check}; }} || exit 1" if command == install else command for command in commands]


def use_historical_monai_torch(commands, row):
    if (row.get("instance_id"), row.get("base_commit")) != software_offline_data.MONAI_TORCH_CASE:
        return commands
    first_activation = commands.index("conda activate testbed") + 1
    wheel = "/opt/halo-offline-data/" + software_offline_data.MONAI_TORCH_WHEEL
    install = f"python -m pip install --no-index --no-deps --force-reinstall '{wheel}' || exit 1"
    return [*commands[:first_activation], install, *commands[first_activation:]]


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
        (row.get("instance_id"), row.get("base_commit")) == PYDANTIC_OFFLINE_CASE
        and observed.get("spec_sha256") == spec_hash
        and software_evidence.typed_observer(observed.get("plugin_sha256"))
        and observed.get("exitstatus") == 1
    ):
        failed.update(
            node
            for node in tests(row, "FAIL_TO_PASS")
            if observed.get("call_failures", {}).get(node) == "ValidationError"
            and observed.get("local_error_types", {}).get(node) == "pydantic_core._pydantic_core.ValidationError"
        )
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
    if (
        (row.get("instance_id"), row.get("base_commit")) in MONAI_RUNTIME_FAILURES
        and observed.get("spec_sha256") == spec_hash
        and software_evidence.typed_observer(observed.get("plugin_sha256"))
        and observed.get("exitstatus") == 1
    ):
        failed.update(
            node
            for node in set(report.get("monai_runtime_failures", ())) & set(tests(row, "FAIL_TO_PASS"))
            if observed.get("call_failures", {}).get(node) == "RuntimeError"
            and observed.get("local_error_types", {}).get(node) == "builtins.RuntimeError"
        )
    if (
        (row.get("instance_id"), row.get("base_commit")) == software_offline_data.MONAI_NGC_CASE
        and "offline_data_sha256" in pin
        and report.get("monai_ngc_wrong_path") is True
        and observed.get("spec_sha256") == spec_hash
        and software_evidence.typed_observer(observed.get("plugin_sha256"))
        and observed.get("exitstatus") == 1
        and observed.get("call_failures", {}).get(MONAI_NGC_NODE) == "FileNotFoundError"
        and MONAI_NGC_NODE in tests(row, "FAIL_TO_PASS")
    ):
        failed.add(MONAI_NGC_NODE)
    expected = TYPED_LOCAL_FAILURES.get((row.get("instance_id"), row.get("base_commit")))
    if expected:
        failed.update(
            software_evidence.typed_failures(observed, spec_hash, expected).intersection(tests(row, "FAIL_TO_PASS"))
        )
    if expected_witness := RUNTIME_FAILURE_WITNESSES.get((row.get("instance_id"), row.get("base_commit"))):
        node, exception_type, witness = expected_witness
        if (
            node in tests(row, "FAIL_TO_PASS")
            and observed.get("spec_sha256") == spec_hash
            and observed.get("plugin_sha256") in software_evidence.RUNTIME_WITNESS_PLUGIN_HASHES
            and observed.get("exitstatus") == 1
            and observed.get("call_failures", {}).get(node) == exception_type
            and observed.get("runtime_failure_witnesses", {}).get(node) == witness
        ):
            failed.add(node)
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
        log = dest / f"logs-{name}/run_instance.log"
        if (
            digest(data) != record[name]
            or receipt["patch_sha256"] != expected
            or not software_evidence.completed_within_test_limit(receipt["report"], log)
            or verdict(task, receipt) != score
        ):
            return False
    return True


def restore_verified_controls(task):
    iid = task["id"]
    fixture_dir = directory(iid)
    folder = control_directory(fixture_dir)
    if not (folder / "logs-negative/native-receipt.json").is_file():
        return False
    _, pin = source(iid)
    pin = grading_binding(pin)
    saved = software_evidence.recover_control_evidence(task, folder, fixture_dir / "positive.diff", pin, verdict)
    if not saved:
        return False
    for name, data in saved.items():
        atomic(folder / f"{name}.json", data)
    atomic(folder / "controls.json", canonical({"binding": pin, **{name: digest(data) for name, data in saved.items()}}))
    return has_controls(iid)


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
    if pin.get("runtime_setup") == PANDAS_CYTHON_SETUP:
        install = PANDAS_EDITABLE_INSTALL
        stock = f"python -m pip install 'numpy<2'; {install}; pip uninstall pytest-qt -y;"
        if commands.count(stock) != 1:
            raise ValueError("Unexpected native pandas Cython build command")
        commands[commands.index(stock)] = stock.replace(install, f"{install} -Ccompile-args=-j{patch_cpus()}", 1)
    else:
        commands = reuse_pandas_extensions(commands, row, patch_data)
    commands = use_preinstalled_pydantic(commands, row)
    commands = use_historical_monai_torch(commands, row)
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
    offline = None
    if "offline_data_sha256" in pin:
        offline = directory(iid) / "offline-data.tar"
        if file_hash(offline) != pin["offline_data_sha256"]:
            raise ValueError("Pinned Gym offline test data archive changed")
    run_id = "gym-" + uuid.uuid4().hex
    patch_text = patch_data.decode()
    pred = {"instance_id": spec.instance_id, "model_name_or_path": "policy", "model_patch": patch_text}

    observer = software_evidence.PLUGIN.read_bytes()
    actual = {}
    original_cleanup = harness.cleanup_container
    original_test = harness.exec_run_with_timeout
    timed_out = False

    def run_test(container, command, timeout):
        nonlocal timed_out
        output, expired, elapsed = original_test(container, command, timeout)
        timed_out = expired is True
        if (
            calibrating
            and not timed_out
            and pin.get("runtime_setup") == PANDAS_CYTHON_SETUP
            and "metadata-generation-failed" in output
        ):
            detail = container.exec_run(["tail", "-n", "120", "/testbed/build/cp310/meson-logs/meson-log.txt"])
            if detail.exit_code == 0:
                output += "\nMeson build log\n" + detail.output.decode(errors="replace")
        return output, expired, elapsed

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
            environment=container_environment(image_env, pin, offline=offline is not None),
        )
        assets = software_evidence.archive(
            [
                ("software_pytest_evidence.py", observer),
                ("halo-gym-spec.json", gate_spec(row)),
            ]
        )
        if not container.put_archive("/opt", assets):
            raise RuntimeError("Failed to install the passively observing pytest plugin")
        if offline:
            with offline.open("rb") as data:
                if not container.put_archive("/opt", data):
                    raise RuntimeError("Failed to load pinned Gym offline test data")
        return container

    def execute(*unused):
        return harness.run_instance(spec, pred, False, False, client, run_id, timeout=NATIVE_TEST_SECONDS)

    folder = Path("logs/run_evaluation") / run_id / "policy" / spec.instance_id
    try:
        with (
            patch.object(harness, "build_container", prebuilt),
            patch.object(harness, "cleanup_container", cleanup),
            patch.object(harness, "exec_run_with_timeout", run_test),
        ):
            final = bounded_run(execute, pred, row, run_id)
    except GradingDeadline:
        software_evidence.preserve_case_deadline(
            run_id, folder, dest.parent / ("logs-" + dest.stem), pin, patch_data, source_timed_out=timed_out
        )
        raise
    if not final:
        if calibrating or timed_out:
            software_evidence.preserve(
                folder,
                dest.parent / ("logs-" + dest.stem),
                {
                    "status": "timeout" if timed_out else "no_native_report",
                    "source_timeout": NATIVE_TEST_SECONDS,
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
        "source_timeout": NATIVE_TEST_SECONDS,
        "assertion_failures": failed,
        "actual_failures": actual,
    }
    if mypy_typeddict_case(row) and observed_mypy_internal_failure(text):
        report["mypy_typeddict_internal_failure"] = True
    if monai_failures := observed_monai_runtime_failures(row, text):
        report["monai_runtime_failures"] = monai_failures
    if (iid, row["base_commit"]) == software_offline_data.MONAI_NGC_CASE and observed_monai_ngc_wrong_path(text):
        report["monai_ngc_wrong_path"] = True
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


def controls(iid, *, gold_first=False):
    fixture_dir = directory(iid)
    dest = control_directory(fixture_dir)
    _, pin = source(iid)
    dest.mkdir(exist_ok=True)
    record = {"binding": grading_binding(pin)}
    checks = (("negative", "empty.diff", 0.0), ("positive", "positive.diff", 1.0))
    if gold_first:
        checks = reversed(checks)
    for name, patch_file, wanted in checks:
        receipt = dest / (name + ".json")
        if run(iid, fixture_dir / patch_file, receipt, calibrating=True) != wanted:
            raise ValueError("Unexpected control result")
        record[name] = file_hash(receipt)
    tmp = dest / ("controls-" + uuid.uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(record) + "\n")
    tmp.replace(dest / "controls.json")
    if not has_controls(iid):
        raise ValueError("Controls did not validate after persistence")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("patch", type=Path, nargs="?")
    parser.add_argument("receipt", type=Path, nargs="?")
    parser.add_argument("--instance", required=True)
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--gold-first", action="store_true", help="Check the gold patch first during a fixture audit.")
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.instance)
    elif args.controls:
        controls(args.instance, gold_first=args.gold_first)
    elif args.patch is not None and args.receipt is not None:
        print(run(args.instance, args.patch, args.receipt))  # noqa: T201
    else:
        parser.error("Pass PATCH RECEIPT, --prepare or --controls")
