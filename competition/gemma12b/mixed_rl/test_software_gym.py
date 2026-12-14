"""Check controlled changes to native SWE-Gym evaluation."""

import json
import subprocess
import sys
import tarfile
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from competition.gemma12b.mixed_rl import (
    software_evidence,
    software_gym,
    software_offline_data,
    software_pytest_evidence,
)
from competition.gemma12b.mixed_rl.software_gym import reuse_pandas_extensions
from competition.gemma12b.mixed_rl.software_limits import GUEST_CPUS_ENV, NATIVE_TEST_SECONDS, PATCH_CPUS_ENV
from competition.gemma12b.mixed_rl.software_reward import grading_binding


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


def test_image_pull_retries_peer_stream_error_without_carrying_partial_tar(tmp_path, monkeypatch):
    destination = tmp_path / "image.tar"
    commands = []
    waits = []

    def run(command, **kwargs):
        commands.append(command)
        if len(commands) == 1:
            destination.write_bytes(b"partial")
            return SimpleNamespace(returncode=1, stderr="stream error: stream ID 27; INTERNAL_ERROR; received from peer")
        assert not destination.exists()
        destination.write_bytes(b"complete")
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(software_gym, "time", SimpleNamespace(sleep=waits.append))
    software_gym.pull_image("image@sha256:digest", destination)
    assert commands == [[str(software_gym.CRANE), "pull", "image@sha256:digest", str(destination)]] * 2
    assert waits == [1] and destination.read_bytes() == b"complete"


def test_monai_historical_torch_installs_the_pinned_wheel_only_for_its_base():
    iid, commit = software_offline_data.MONAI_TORCH_CASE
    row = {"instance_id": iid, "base_commit": commit}
    commands = ["source /opt/miniconda3/bin/activate", "conda activate testbed", "pytest -rA"]
    rewritten = software_gym.use_historical_monai_torch(commands, row)
    assert rewritten[:2] == commands[:2] and rewritten[-1] == commands[-1]
    assert "--no-index --no-deps" in rewritten[2]
    assert software_offline_data.MONAI_TORCH_WHEEL in rewritten[2]
    assert software_gym.use_historical_monai_torch(commands, {**row, "base_commit": "other"}) == commands


@pytest.mark.parametrize("matching_base", [True, False])
def test_monai_cpu_dispatch_is_bound_to_the_crashing_fixture(tmp_path, monkeypatch, matching_base):
    iid, commit = software_gym.MONAI_GRID_SAMPLE_CASE
    base = commit if matching_base else "another base"
    fixture = json.dumps({"instance_id": iid, "base_commit": base}).encode()
    pin = {
        "instance_id": iid,
        "base_commit": base,
        "harness_revision": software_gym.HREV,
        "fixture_sha256": software_gym.digest(fixture),
    }
    monkeypatch.setattr(software_gym, "directory", lambda _: tmp_path)
    (tmp_path / "fixture.json").write_bytes(fixture)
    (tmp_path / "binding.json").write_text(json.dumps(pin))
    _, binding = software_gym.source(iid)
    assert binding.get("runtime_setup") == (software_gym.MONAI_GRID_SAMPLE_SETUP if matching_base else None)


@pytest.mark.parametrize(
    ("repo", "cpus", "expected"),
    [
        ("modin-project/modin", "2", "2"),
        ("modin-project/modin", "4", "4"),
        ("other/project", "2", None),
    ],
)
def test_modin_worker_count_matches_the_bound_patch_allocation(tmp_path, monkeypatch, repo, cpus, expected):
    owner, project = repo.split("/")
    iid = f"{owner}__{project}-1"
    fixture = json.dumps({"instance_id": iid, "repo": repo}).encode()
    pin = {
        "instance_id": iid,
        "base_commit": "a" * 40,
        "harness_revision": software_gym.HREV,
        "fixture_sha256": software_gym.digest(fixture),
    }
    monkeypatch.setattr(software_gym, "directory", lambda _: tmp_path)
    monkeypatch.setenv(GUEST_CPUS_ENV, "4")
    monkeypatch.setenv(PATCH_CPUS_ENV, cpus)
    (tmp_path / "fixture.json").write_bytes(fixture)
    (tmp_path / "binding.json").write_text(json.dumps(pin))
    _, binding = software_gym.source(iid)
    binding = grading_binding(binding)
    assert binding.get("runtime_setup") == (software_gym.MODIN_PATCH_CPUS_SETUP if expected else None)
    environment = software_gym.container_environment({}, binding, offline=False)
    assert environment.get("MODIN_CPUS") == expected
    assert environment.get("MODIN_NPARTITIONS") == ("4" if expected else None)
    image_env = {"MODIN_NPARTITIONS": "3"}
    environment = software_gym.container_environment(image_env, binding, offline=False)
    assert environment.get("MODIN_NPARTITIONS") == ("3" if expected else None)


@pytest.mark.parametrize(("stock_path", "expected"), [(None, "/opt"), (":/vendor:", "/opt:/vendor")])
def test_pandas_cython_build_does_not_add_cwd_to_pythonpath(tmp_path, monkeypatch, stock_path, expected):
    iid, commit = sorted(software_gym.PANDAS_CYTHON_CASES)[0]
    fixture = json.dumps({"instance_id": iid, "repo": "pandas-dev/pandas"}).encode()
    pin = {
        "instance_id": iid,
        "base_commit": commit,
        "harness_revision": software_gym.HREV,
        "fixture_sha256": software_gym.digest(fixture),
    }
    monkeypatch.setattr(software_gym, "directory", lambda _: tmp_path)
    (tmp_path / "fixture.json").write_bytes(fixture)
    (tmp_path / "binding.json").write_text(json.dumps(pin))
    _, binding = software_gym.source(iid)
    assert binding["runtime_setup"] == software_gym.PANDAS_CYTHON_SETUP
    image_env = {} if stock_path is None else {"PYTHONPATH": stock_path}
    assert software_gym.container_environment(image_env, binding, offline=False)["PYTHONPATH"] == expected


def test_monai_offline_archive_verifies_and_reuses_the_pinned_payload(tmp_path, monkeypatch):
    iid = "Project-MONAI__MONAI-test"
    commit = "test revision"
    data = {
        "https://example.com/asset.bin": b"official fixture",
        "https://example.com/file/one/download": b"first file",
        "https://example.com/item/two/download": b"second file",
    }
    binding = {"instance_id": iid, "base_commit": commit}
    monkeypatch.setitem(
        software_offline_data.MONAI_GYM_DOWNLOADS, (iid, commit),
        {url: software_gym.digest(body) for url, body in data.items()},
    )
    requests = []

    def get(address, **kwargs):
        requests.append(address)
        return nullcontext(SimpleNamespace(content=data[address], raise_for_status=lambda: None))

    monkeypatch.setattr(software_offline_data.requests, "get", get)
    assert software_offline_data.prepare_gym(tmp_path, binding)
    archive = tmp_path / "offline-data.tar"
    assert binding["offline_data_sha256"] == software_gym.file_hash(archive)
    with tarfile.open(archive) as tar:
        manifest = json.load(tar.extractfile("halo-offline-data/urls.json"))
        assert manifest["https://example.com/asset.bin"] == "asset.bin"
        assert len(set(manifest.values())) == len(data)
        assert {url: tar.extractfile(f"halo-offline-data/{name}").read() for url, name in manifest.items()} == data
    assert not software_offline_data.prepare_gym(tmp_path, binding)
    assert requests == list(data)


def test_monai_ngc_wrong_path_requires_a_verified_extraction_in_the_same_test_directory():
    title = software_gym.MONAI_NGC_NODE.partition("::")[2].replace("::", ".")
    miss = (
        "E  FileNotFoundError: [Errno 2] No such file or directory: "
        "'/tmp/tmpcase/monai_spleen_ct_segmentation/models/model.pt'"
    )
    extracted = "2026-12-05 - INFO - Writing into directory: /tmp/tmpcase/spleen_ct_segmentation."
    verified = "2026-12-05 - INFO - Verified 'model.pt', md5: b418a2dc8672ce2fd98dc255036e7a3d."
    text = "\n".join((f"____ {title} ____", miss, extracted, verified, "=== short test summary info ===\n"))
    assert software_gym.observed_monai_ngc_wrong_path(text)
    assert not software_gym.observed_monai_ngc_wrong_path(text.replace(extracted, ""))
    assert not software_gym.observed_monai_ngc_wrong_path(text.replace(verified, ""))
    assert not software_gym.observed_monai_ngc_wrong_path(text.replace(extracted, extracted.replace("tmpcase", "tmp2")))


def test_new_standalone_script_keeps_native_extensions():
    install = "python -m pip install -ve . --no-build-isolation -Ceditable-verbose=true"
    row = {"repo": "pandas-dev/pandas", "base_commit": "d" * 40}
    script = b"diff --git a/reproduce_issue.py b/reproduce_issue.py\nnew file mode 100644\n--- /dev/null\n+++ b/reproduce_issue.py\n@@ -0,0 +1 @@\n+x = 0\n"
    assert reuse_pandas_extensions([install], row, script) != [install]
    for excluded in (b"setup.py", b"conftest.py", b"pandas.py", b"sitecustomize.py"):
        assert reuse_pandas_extensions([install], row, script.replace(b"reproduce_issue.py", excluded)) == [install]
    assert reuse_pandas_extensions([install], row, script.replace(b"100644", b"120000")) == [install]


def test_pinned_pandas_probe_accepts_the_meson_build_tree():
    iid, base = software_gym.PANDAS_EDITABLE_CASE
    row = {"repo": "pandas-dev/pandas", "instance_id": iid, "base_commit": base}
    command = "python -m pip install -ve . --no-build-isolation -Ceditable-verbose=true"
    assert 'extension.is_relative_to(root.parent / "build")' in reuse_pandas_extensions([command], row, b"")[0]
    assert 'extension.is_relative_to(root.parent / "build")' not in reuse_pandas_extensions(
        [command], {**row, "instance_id": "pandas-dev__pandas-100"}, b""
    )[0]


def test_pinned_pandas_meson_reuses_extensions_for_io_and_plotting_only_at_the_bound_base():
    iid = "pandas-dev__pandas-50056"
    row = {"repo": "pandas-dev/pandas", "instance_id": iid, "base_commit": software_gym.PANDAS_MESON_CASES[iid]}
    install = "python -m pip install -ve . --no-build-isolation -Ceditable-verbose=true"
    for path in ("pandas/io/parsers/arrow_parser_wrapper.py", "pandas/plotting/_matplotlib/core.py"):
        diff = f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-before\n+after\n".encode()
        command = reuse_pandas_extensions([install], row, diff)[0]
        assert 'extension.is_relative_to(root.parent / "build")' in command
        assert row["base_commit"] in command
        assert reuse_pandas_extensions([install], {**row, "base_commit": "d" * 40}, diff) == [install]
        assert reuse_pandas_extensions([install], row, diff.replace(b".py", b".pyx")) == [install]


def test_pinned_pydantic_setup_and_validation_error(monkeypatch):
    iid, base = software_gym.PYDANTIC_OFFLINE_CASE
    node = "tests/test_edge_cases.py::test_str_method_inheritance"
    row = {"instance_id": iid, "base_commit": base, "FAIL_TO_PASS": [node], "PASS_TO_PASS": []}
    install = 'export PATH="$HOME/.local/bin:$PATH"; pdm add pre-commit; make install;'
    commands = software_gym.use_preinstalled_pydantic([install, "pytest"], row)
    assert "pdm add" not in commands[0] and 'version("pydantic-core") == "0.7.1"' in commands[0]
    assert commands[1] == "pytest"
    assert software_gym.use_preinstalled_pydantic([install], {**row, "base_commit": "0" * 40}) == [install]

    pin = {"dataset_revision": "gym"}
    monkeypatch.setattr(software_gym, "source", lambda _: (row, pin))
    patch_hash = software_gym.digest(b"")
    observed = {
        "plugin_sha256": software_evidence.CURRENT_PLUGIN_SHA256,
        "spec_sha256": software_gym.digest(software_gym.gate_spec(row)),
        "exitstatus": 1,
        "call_failures": {node: "ValidationError"},
        "local_error_types": {node: "pydantic_core._pydantic_core.ValidationError"},
    }
    report = {
        "status": "completed",
        "binding": grading_binding(pin),
        "patch_sha256": patch_hash,
        "assertion_failures": [],
        "actual_failures": observed,
        "native": {
            "patch_successfully_applied": True,
            "resolved": False,
            "tests_status": {"FAIL_TO_PASS": {"failure": [node]}, "PASS_TO_PASS": {"failure": []}},
        },
    }
    task = {"id": iid, "source": "swe_gym", "env": {"dataset_revision": "gym"}}
    evidence = {"patch": "", "patch_sha256": patch_hash, "report": report}
    assert software_gym.verdict(task, evidence) == 0
    observed["local_error_types"][node] = "example.ValidationError"
    with pytest.raises(ValueError, match="No confirmed"):
        software_gym.verdict(task, evidence)


def test_mypy_internal_error_requires_the_specific_pytest_failure():
    output = """________________ testCannotCreateTypedDictWithDecoratedFunction ________________
data: /testbed/test-data/unit/check-typeddict.test:224:
SystemExit: 2
----------------------------- Captured stdout call -----------------------------
  File "/testbed/mypy/messages.py", line 2422, in find_type_overlaps
  File "/testbed/mypy/nodes.py", line 3178, in __getattribute__
AssertionError: fallback can't be filled out until semanal
----------------------------- Captured stderr call -----------------------------
main:5: error: INTERNAL ERROR -- Please try using mypy master on GitHub:
==================================== PASSES ====================================
"""
    assert software_gym.observed_mypy_internal_failure(output)
    assert not software_gym.observed_mypy_internal_failure(output.replace("SystemExit: 2", "SystemExit: 1"))
    assert not software_gym.observed_mypy_internal_failure(output.replace("/testbed/mypy/nodes.py", "/other/nodes.py"))
    assert not software_gym.observed_mypy_internal_failure(
        output.replace(
            "----------------------------- Captured stdout call", "_______ testUnrelated _______\nCaptured stdout call"
        )
    )


@pytest.mark.parametrize(
    ("number", "node", "message"),
    [
        ("3530", "tests/test_one_of.py::TestOneOf::test_inverse_3", "No invertible transforms have been applied"),
        ("3678", "tests/test_load_image.py::TestLoadImage::test_channel_dim_0", "Unknown type: itkMatrixF44"),
        ("5433", "tests/test_load_image.py::TestLoadImageMeta::test_correct_1", "Unknown type: itkMatrixF44"),
        (
            "6405",
            "tests/test_crop_foreground.py::TestCropForeground::test_inverse_pending_ops_00",
            "Error CropForeground getting the most recently applied invertible transform Pad 123 != 456.",
        ),
        (
            "4218",
            "tests/test_meta_tensor.py::TestMetaTensor::test_add_0",
            "The default implementation of __deepcopy__() for non-wrapper subclasses only works for subclass types "
            "that implement new_empty() and for which that function returns another instance of the same subclass.",
        ),
    ],
)
def test_monai_runtime_failure_requires_pinned_node_trace_and_observer(number, node, message, monkeypatch):
    iid = f"Project-MONAI__MONAI-{number}"
    base = next(base for issue, base in software_gym.MONAI_RUNTIME_FAILURES if issue == iid)
    row = {"instance_id": iid, "base_commit": base, "FAIL_TO_PASS": [node], "PASS_TO_PASS": []}
    title = node.partition("::")[2].replace("::", ".")
    text = f"=== FAILURES ===\n____ {title} ____\nE  RuntimeError: {message}\n=== short test summary info ===\n"
    assert software_gym.observed_monai_runtime_failures(row, text) == [node]
    assert software_gym.observed_monai_runtime_failures(row, text.replace(title, "other_test")) == []
    assert software_gym.observed_monai_runtime_failures(row, text.replace(message, "Out of memory")) == []
    assert software_gym.observed_monai_runtime_failures({**row, "base_commit": "other"}, text) == []
    duplicate = text.replace("=== short", f"____ {title} ____\n=== short")
    assert software_gym.observed_monai_runtime_failures(row, duplicate) == []

    pin = {"dataset_revision": "gym"}
    task = {"id": iid, "source": "swe_gym", "env": pin}
    monkeypatch.setattr(software_gym, "source", lambda _: (row, pin))
    patch_hash = software_gym.digest(b"")
    actual = {
        "plugin_sha256": software_evidence.CURRENT_PLUGIN_SHA256,
        "spec_sha256": software_gym.digest(software_gym.gate_spec(row)),
        "exitstatus": 1,
        "call_failures": {node: "RuntimeError"},
        "local_error_types": {node: "builtins.RuntimeError"},
    }
    report = {
        "status": "completed",
        "binding": grading_binding(pin),
        "patch_sha256": patch_hash,
        "assertion_failures": [],
        "actual_failures": actual,
        "monai_runtime_failures": [node],
        "native": {
            "patch_successfully_applied": True,
            "resolved": False,
            "tests_status": {"FAIL_TO_PASS": {"failure": [node]}, "PASS_TO_PASS": {"failure": []}},
        },
    }
    evidence = {"patch": "", "patch_sha256": patch_hash, "report": report}
    assert software_gym.verdict(task, evidence) == 0
    actual["local_error_types"].clear()
    with pytest.raises(ValueError, match="No confirmed"):
        software_gym.verdict(task, evidence)


@pytest.mark.parametrize(
    ("iid", "node", "kind", "qualified"),
    [
        (
            "dask__dask-7056",
            "dask/array/tests/test_linalg.py::test_lstsq[20-10-5-True]",
            "ComplexWarning",
            "numpy.ComplexWarning",
        ),
        (
            "dask__dask-10009",
            "dask/array/tests/test_reductions.py::test_reductions_1D[c8]",
            "ComplexWarning",
            "numpy.ComplexWarning",
        ),
        (
            "dask__dask-10972",
            "dask/dataframe/io/tests/test_csv.py::test_encoding_gh601[utf-16]",
            "UnicodeDecodeError",
            "builtins.UnicodeDecodeError",
        ),
        (
            "facebookresearch__hydra-892",
            "tests/test_completion.py::TestMultirunCompletion::test_completion_plugin_multirun[multirun1]",
            "ConfigCompositionException",
            "hydra.errors.ConfigCompositionException",
        ),
        (
            "facebookresearch__hydra-1731",
            "tests/defaults_list/test_defaults_tree.py::test_legacy_hydra_overrides_from_primary_config"
            "[legacy_override_hydra+external1]",
            "ConfigCompositionException",
            "hydra.errors.ConfigCompositionException",
        ),
        (
            "iterative__dvc-8251",
            "tests/func/test_dvcfile.py::test_dvcfile_load_dump_stage_with_desc_meta",
            "YAMLValidationError",
            "dvc.utils.strictyaml.YAMLValidationError",
        ),
        (
            "iterative__dvc-8904",
            "tests/func/parsing/test_foreach.py::test_with_dict_with_non_str_keys",
            "EntryNotFound",
            "dvc.parsing.EntryNotFound",
        ),
        (
            "pandas-dev__pandas-47794",
            "pandas/tests/tools/test_to_datetime.py::test_to_datetime_cache_coerce_50_lines_outofbounds[50]",
            "OutOfBoundsDatetime",
            "pandas._libs.tslibs.np_datetime.OutOfBoundsDatetime",
        ),
        (
            "pandas-dev__pandas-48178",
            "pandas/tests/frame/indexing/test_indexing.py::TestDataFrameIndexing::test_loc_named_tuple_for_midx",
            "InvalidIndexError",
            "pandas.errors.InvalidIndexError",
        ),
        (
            "pandas-dev__pandas-53672",
            "pandas/tests/libs/test_lib.py::TestIndexing::test_is_range_indexer_big_n[int64]",
            "OverflowError",
            "builtins.OverflowError",
        ),
        (
            "pydantic__pydantic-9287",
            "tests/test_json_schema.py::test_pydantic_types_as_default_values[builtin-dataclass]",
            "PydanticUserError",
            "pydantic.errors.PydanticUserError",
        ),
    ],
)
def test_local_error_requires_the_bound_native_failure_and_typed_observer(iid, node, kind, qualified, monkeypatch):
    base = next(base for issue, base in software_gym.TYPED_LOCAL_FAILURES if issue == iid)
    row = {"instance_id": iid, "base_commit": base, "FAIL_TO_PASS": [node], "PASS_TO_PASS": []}
    pin = {"dataset_revision": "gym"}
    monkeypatch.setattr(software_gym, "source", lambda _: (row, pin))
    task = {"id": iid, "source": "swe_gym", "env": pin}
    patch_hash = software_gym.digest(b"")
    observed = {
        "plugin_sha256": software_evidence.CURRENT_PLUGIN_SHA256,
        "spec_sha256": software_gym.digest(software_gym.gate_spec(row)),
        "exitstatus": 1,
        "call_failures": {node: kind},
        "local_error_types": {node: qualified},
    }
    report = {
        "status": "completed",
        "binding": grading_binding(pin),
        "patch_sha256": patch_hash,
        "assertion_failures": [],
        "actual_failures": observed,
        "native": {
            "patch_successfully_applied": True,
            "resolved": False,
            "tests_status": {"FAIL_TO_PASS": {"failure": [node]}, "PASS_TO_PASS": {"failure": []}},
        },
    }
    evidence = {"patch": "", "patch_sha256": patch_hash, "report": report}
    assert software_gym.verdict(task, evidence) == 0
    row["base_commit"] = "different"
    with pytest.raises(ValueError, match="No confirmed"):
        software_gym.verdict(task, evidence)
    row["base_commit"] = base
    observed["local_error_types"][node] = f"unrelated.{kind}"
    with pytest.raises(ValueError, match="No confirmed"):
        software_gym.verdict(task, evidence)
    observed["local_error_types"][node] = qualified
    observed["plugin_sha256"] = "untrusted"
    with pytest.raises(ValueError, match="No confirmed"):
        software_gym.verdict(task, evidence)


def test_hydra_witness_requires_the_child_arguments_and_call_stderr(tmp_path):
    path = "examples/tutorials/basic/your_first_hydra_app/5_defaults/my_app.py"
    script = tmp_path / path
    script.parent.mkdir(parents=True)
    script.write_text(
        "import argparse\n"
        "parser = argparse.ArgumentParser()\n"
        "parser.add_argument('override')\n"
        "parser.add_argument('--cfg')\n"
        "parser.parse_args()\n"
    )
    argv = [sys.executable, path, "hydra.run.dir=/example", "--cfg=job", "--package=db.driver"]
    with pytest.raises(subprocess.CalledProcessError) as failure:
        subprocess.run(argv, cwd=tmp_path, capture_output=True, text=True, check=True)
    exc = failure.value
    sections = [("Captured stderr call", exc.stderr)]
    witness = software_pytest_evidence.runtime_failure_witness
    assert witness(None, exc, sections) == "hydra_cli_package_option"
    assert witness(None, exc, [("Captured stderr setup", exc.stderr)]) is None
    assert witness(None, exc, [("Captured stderr call", exc.stderr.replace("unrecognized", "unexpected"))]) is None
    unraised = subprocess.CalledProcessError(exc.returncode, argv, stderr=exc.stderr)
    assert witness(None, unraised, sections) is None
    exc.returncode = 1
    assert witness(None, exc, sections) is None
    exc.returncode = 2
    exc.cmd = [*argv[:-1], "--unknown"]
    assert witness(None, exc, sections) is None


@pytest.mark.parametrize(
    ("filename", "helper", "expected"),
    [
        (".gitignore", "tests/utils/__init__.py", "dvc_import_gitignore"),
        ("other", "tests/utils/__init__.py", None),
        (".gitignore", "elsewhere.py", None),
    ],
)
def test_dvc_witness_requires_the_gitignore_read_in_the_official_test(
    tmp_path, monkeypatch, filename, helper, expected
):
    monkeypatch.chdir(tmp_path)
    source = {}
    exec(
        compile(
            "def get_gitignore_content(name):\n    with open(name) as stream: return stream.read()\n",
            str(tmp_path / helper),
            "exec",
        ),
        source,
    )
    exec(
        compile(
            "def test_import_url_to_remote_absolute(name):\n    return get_gitignore_content(name)\n",
            str(tmp_path / "tests/func/test_import_url.py"),
            "exec",
        ),
        source,
    )
    with pytest.raises(FileNotFoundError) as failure:
        source["test_import_url_to_remote_absolute"](filename)
    item = SimpleNamespace(config=SimpleNamespace(rootpath=tmp_path))
    assert software_pytest_evidence.runtime_failure_witness(item, failure.value, []) == expected


@pytest.mark.parametrize("case", list(software_gym.RUNTIME_FAILURE_WITNESSES))
def test_gym_runtime_witness_requires_the_bound_observer_and_test(case, monkeypatch):
    iid, base = case
    node, exception_type, witness = software_gym.RUNTIME_FAILURE_WITNESSES[case]
    row = {"instance_id": iid, "base_commit": base, "FAIL_TO_PASS": [node], "PASS_TO_PASS": []}
    pin = {"dataset_revision": "gym"}
    monkeypatch.setattr(software_gym, "source", lambda _: (row, pin))
    task = {"id": iid, "source": "swe_gym", "env": pin}
    patch_hash = software_gym.digest(b"")
    observed = {
        "plugin_sha256": software_evidence.CURRENT_PLUGIN_SHA256,
        "spec_sha256": software_gym.digest(software_gym.gate_spec(row)),
        "exitstatus": 1,
        "call_failures": {node: exception_type},
        "runtime_failure_witnesses": {node: witness},
    }
    native_failures = {"failure": [node]}
    report = {
        "status": "completed",
        "binding": grading_binding(pin),
        "patch_sha256": patch_hash,
        "assertion_failures": [],
        "actual_failures": observed,
        "native": {
            "patch_successfully_applied": True,
            "resolved": False,
            "tests_status": {"FAIL_TO_PASS": native_failures, "PASS_TO_PASS": {"failure": []}},
        },
    }
    evidence = {"patch": "", "patch_sha256": patch_hash, "report": report}
    assert software_gym.verdict(task, evidence) == 0
    for record, key, value in (
        (row, "base_commit", "other-base"),
        (observed, "plugin_sha256", software_evidence.QRCODE_GUARD_PLUGIN_SHA256),
        (observed, "spec_sha256", "other-test-spec"),
        (observed, "exitstatus", 2),
        (observed, "call_failures", {node: "UnrelatedError"}),
        (observed, "runtime_failure_witnesses", {"other-test": witness}),
        (observed, "runtime_failure_witnesses", {node: "other-witness"}),
        (native_failures, "failure", ["other-test"]),
    ):
        with monkeypatch.context() as scope:
            scope.setitem(record, key, value)
            with pytest.raises(ValueError, match="No confirmed"):
                software_gym.verdict(task, evidence)


def test_mypy_system_exit_bound_to_fixture_and_native_observer(monkeypatch):
    iid, commit = software_gym.MYPY_TYPEDDICT_CASE
    node = software_gym.MYPY_TYPEDDICT_NODE
    row = {"instance_id": iid, "base_commit": commit, "FAIL_TO_PASS": [node], "PASS_TO_PASS": ["other_test"]}
    pin = {"dataset_revision": "gym"}
    task = {"id": iid, "source": "swe_gym", "env": {"dataset_revision": "gym"}}
    monkeypatch.setattr(software_gym, "source", lambda _: (row, pin))
    patch_hash = software_gym.digest(b"")
    observer = {
        "spec_sha256": software_gym.digest(software_gym.gate_spec(row)),
        "plugin_sha256": software_gym.digest(software_evidence.PLUGIN.read_bytes()),
        "exitstatus": 1,
        "call_failures": {node: "SystemExit"},
    }
    report = {
        "binding": pin,
        "patch_sha256": patch_hash,
        "status": "completed",
        "native": {
            "patch_successfully_applied": True,
            "resolved": False,
            "tests_status": {"FAIL_TO_PASS": {"failure": [node]}, "PASS_TO_PASS": {"failure": []}},
        },
        "assertion_failures": [],
        "actual_failures": observer,
        "mypy_typeddict_internal_failure": True,
    }
    evidence = {"patch": "", "patch_sha256": patch_hash, "report": report}
    assert software_gym.verdict(task, evidence) == 0.0
    for invalid in (
        {**report, "mypy_typeddict_internal_failure": False},
        {**report, "actual_failures": {**observer, "spec_sha256": "other"}},
        {**report, "actual_failures": {**observer, "plugin_sha256": "other"}},
        {**report, "actual_failures": {**observer, "call_failures": {"other_test": "SystemExit"}}},
    ):
        with pytest.raises(ValueError, match="No confirmed"):
            software_gym.verdict(task, {**evidence, "report": invalid})
    row["base_commit"] = "8" * 40
    with pytest.raises(ValueError, match="No confirmed"):
        software_gym.verdict(task, evidence)


def test_gym_syntax_failure_requires_changed_source_and_failed_official_collection(monkeypatch):
    node = "tests/test_upstream.py::test_expected"
    iid = "maintainer__package-1"
    row = {"instance_id": iid, "FAIL_TO_PASS": [node], "PASS_TO_PASS": []}
    pin = {"dataset_revision": "gym"}
    task = {"id": iid, "source": "swe_gym", "env": {"dataset_revision": "gym"}}
    monkeypatch.setattr(software_gym, "source", lambda _: (row, pin))
    old, new = "a" * 40, "b" * 40
    patch = (
        f"diff --git a/src/example.py b/src/example.py\nindex {old}..{new} 100644\n"
        "--- a/src/example.py\n+++ b/src/example.py\n@@ -1 +1 @@\n-x = 1\n+if :\n"
    )
    patch_hash = software_gym.digest(patch.encode())
    observer = {
        "spec_sha256": software_gym.digest(software_gym.gate_spec(row)),
        "plugin_sha256": software_evidence.CURRENT_PLUGIN_SHA256,
        "exitstatus": 2,
        "call_failures": {},
        "collection_syntax_errors": {
            "tests/test_upstream.py": {"source": "src/example.py", "blob": new, "kind": "SyntaxError"},
        },
    }
    report = {
        "binding": pin,
        "patch_sha256": patch_hash,
        "status": "completed",
        "native": {
            "patch_successfully_applied": True,
            "resolved": False,
            "tests_status": {"FAIL_TO_PASS": {"failure": [node]}, "PASS_TO_PASS": {"failure": []}},
        },
        "assertion_failures": [],
        "actual_failures": observer,
    }
    evidence = {"patch": patch, "patch_sha256": patch_hash, "report": report}
    assert software_gym.verdict(task, evidence) == 0.0
    for invalid in (
        {**observer, "exitstatus": 3},
        {**observer, "spec_sha256": "another fixture"},
        {**observer, "plugin_sha256": "untrusted"},
        {**observer, "collection_syntax_errors": {"test_extra.py": {"blob": new, "source": "src/example.py"}}},
        {
            **observer,
            "collection_syntax_errors": {
                "tests/test_upstream.py": {"blob": old, "source": "src/example.py", "kind": "SyntaxError"},
            },
        },
    ):
        bad = {**evidence, "report": {**report, "actual_failures": invalid}}
        with pytest.raises(ValueError, match="No confirmed"):
            software_gym.verdict(task, bad)


def test_gym_controls_keep_legacy_fixture_paths_and_bind_allocation(tmp_path, monkeypatch):
    iid = "maintainer__package-1"
    bug = "tests/test_bug.py::test_reported_bug"
    row = {"FAIL_TO_PASS": [bug], "PASS_TO_PASS": []}
    pin = {"dataset_revision": "gym", "positive_diff_sha256": software_gym.digest(b"gold")}
    task = {"id": iid, "source": "swe_gym", "env": {"dataset_revision": "gym"}}
    monkeypatch.setattr(software_gym, "source", lambda _: (row, pin))
    monkeypatch.setattr(software_gym, "directory", lambda _: tmp_path)
    (tmp_path / "positive.diff").write_text("gold")
    (tmp_path / "empty.diff").write_text("")
    executed = []

    def run_control(iid, path, output, *, calibrating):
        assert calibrating and path.parent == tmp_path
        executed.append(output.stem)
        patch = path.read_text()
        digest = software_gym.digest(patch.encode())
        evidence = {
            "patch": patch,
            "patch_sha256": digest,
            "report": {
                "binding": grading_binding(pin),
                "patch_sha256": digest,
                "status": "completed",
                "source_timeout": NATIVE_TEST_SECONDS,
                "native": {
                    "patch_successfully_applied": True,
                    "resolved": bool(patch),
                    "tests_status": {
                        "FAIL_TO_PASS": {"success": [bug] if patch else [], "failure": [] if patch else [bug]},
                        "PASS_TO_PASS": {"success": [], "failure": []},
                    },
                },
                "assertion_failures": [] if patch else [bug],
            },
        }
        output.write_text(json.dumps(evidence))
        return software_gym.verdict(task, evidence)

    monkeypatch.setattr(software_gym, "run", run_control)
    monkeypatch.setenv(GUEST_CPUS_ENV, "4")
    monkeypatch.setenv(PATCH_CPUS_ENV, "2")
    software_gym.controls(iid)
    assert software_gym.has_controls(iid)
    assert executed == ["negative", "positive"]
    legacy = (tmp_path / "positive.json").read_bytes()
    (tmp_path / "controls.json").unlink()
    for name in executed:
        receipt = tmp_path / f"{name}.json"
        report = json.loads(receipt.read_bytes())["report"]
        software_evidence.preserve(tmp_path / "missing-logs", tmp_path / f"logs-{name}", report)
        receipt.unlink()
    positive_log = tmp_path / "logs-positive/run_instance.log"
    positive_log.write_text("2026-12-05 17:00:00 - INFO - Test Runtime: 240.01 seconds\n")
    assert not software_gym.restore_verified_controls(task)
    assert not (tmp_path / "negative.json").exists()
    positive_log.write_text("2026-12-05 17:00:00 - INFO - Test Runtime: 240.00 seconds\n")
    assert software_gym.restore_verified_controls(task)
    assert software_gym.has_controls(iid)
    assert executed == ["negative", "positive"]
    recovered = (tmp_path / "positive.json").read_bytes()
    assert json.loads(recovered) == json.loads(legacy)

    monkeypatch.setenv(PATCH_CPUS_ENV, "4")
    assert not software_gym.has_controls(iid)
    executed.clear()
    software_gym.controls(iid, gold_first=True)
    assert executed == ["positive", "negative"]
    assert software_gym.has_controls(iid)
    high = json.loads((tmp_path / "controls-4cpu/positive.json").read_bytes())
    assert high["report"]["binding"]["grading_resources"] == {"cpus": 4, "memory_gib": 8}
    assert software_gym.verdict(task, high) == 1.0
    with pytest.raises(ValueError, match="binding mismatch"):
        software_gym.verdict(task, json.loads(legacy))
    assert (tmp_path / "positive.json").read_bytes() == recovered

    monkeypatch.setenv(GUEST_CPUS_ENV, "8")
    assert not software_gym.has_controls(iid)
    software_gym.controls(iid)
    assert software_gym.has_controls(iid)
    larger = json.loads((tmp_path / "controls-4cpu-8vcpu/positive.json").read_bytes())
    assert larger["report"]["binding"]["grading_resources"] == {"cpus": 4, "memory_gib": 8, "guest_cpus": 8}
    assert software_gym.verdict(task, larger) == 1.0
    with pytest.raises(ValueError, match="binding mismatch"):
        software_gym.verdict(task, high)
