"""Score controller-owned final-patch receipts from the isolated SWE native grader."""

# Native plugins and their incompatible SWE harnesses are imported only in their isolated worker.
# ruff: noqa: PLC0415

import ast
import hashlib
import json
import re
import subprocess
from functools import lru_cache
from pathlib import Path

from competition.gemma12b.mixed_rl import software_evidence, software_syntax
from competition.gemma12b.mixed_rl.pool import atomic, canonical, smith_inline_f2p_paths
from competition.gemma12b.mixed_rl.software_limits import (
    MODIN_PATCH_CPUS_SETUP,
    guest_cpus,
    patch_cpus,
    patch_memory_gib,
)

ROOT = Path(__file__).resolve().parents[3]
FIXTURE = ROOT / "private_record/phase1/jobs/smith-prettytable-grader-20261204"
FIXTURE_ID = "prettytable__prettytable.ca90b055.combine_file__9f0r8icw"
AUTOGRAD_AVX2_CASE = (
    "HIPS__autograd.ac044f0d.func_pm_ctrl_shuffle__tzqxfjtr",
    "306f3c2ec4cdf5a6d56175b5d0085f78c647919c",
    "6069bbfe1502d363b9cb7351ed48d5fdb1b4de323a36036bad6197fb4c2b9858",
    "sha256:de0dcf1bb69d2a85ada0a7abdf3ec224681b333f01c1beb0f692b31fe7f30e20",
)
DVC_HYDRA_CASE = ("iterative__dvc.1d6ea681.pr_8381", "58a21884fc879bc42b370179706af08372f7f1b6")
DVC_CELERY_CASES = {
    ("iterative__dvc.1d6ea681.func_pm_ctrl_shuffle__qzg0qs01", "cb608f29a8a56020c0c621729b5a7c556149aca5"),
    ("iterative__dvc.1d6ea681.pr_8693", "d4e523b4c91c6fc017eef763d91d197bd45863bf"),
}
DVC_CELERY_SETUP = "stock-dvc-safe-python-path-v1"
MODIN_RAY_IMAGE = (
    "jyangballin/swesmith.x86_64.modin-project_1776_modin.8c7799fd",
    "sha256:7ffcac5edafb4ccd8e043f3ca1e8c769ca8df2e15afd98fb4c3283b22ee357a4",
)
PYDANTIC_UV_IMAGE = (
    "jyangballin/swesmith.x86_64.pydantic_1776_pydantic.acb0f10f",
    "sha256:ce89ce86b3cf29d8cfd4db95a8b5f899292ab1d090095a7c5851f33598c07d0f",
)
PYDANTIC_UV_SETUP = "stock-pydantic-uv-lock-v1"
PDFMINER_JBIG2_CASE = (
    "pdfminer__pdfminer.six.1a8bd2f7.func_pm_class_rm_funcs__3q0lmbf6",
    "18eb12a12e48a4c9a6069e90c8c08e71766a224d",
)
PDFMINER_JBIG2_NODE = "tests/test_tools_pdf2txt.py::TestDumpImages::test_jbig2_image_export"
PARSIMONIOUS_EQUALITY_CASE = (
    "erikrose__parsimonious.0d3f5f93.func_basic__uh8ks3yr",
    "c9fa1400d9ad29efe25f579421d1a28361debfa2",
)
PARSIMONIOUS_EQUALITY_NODE = "parsimonious/tests/test_grammar.py::GrammarTests::test_equal"
TENACITY_NATIVE_ORDER_CASE = ("jd__tenacity.0d40e76f.func_basic__ogh8drsw", "021307e701a481fac78f1d36dc079b64d64309aa")
ARROW_NATIVE_ORDER_CASE = ("arrow-py__arrow.1d70d009.func_basic__elo5yxxz", "72c63c1766533a0d221e374d637362bbd058fbe9")
RISTRETTO_TREE_CASE = (
    "hypermodeinc__ristretto.da570116.func_pm_flip_operators__32i608eh",
    "29ef7d0d28bd5cf086fa0b5a004120bf705eb170",
)
BIGCACHE_RESET_CASE = ("allegro__bigcache.5aa251c4.lm_modify__p4apr6nq", "236e16eabd3409f4a5419643a6a00140e3ff348d")
BIGCACHE_RESET_TEST = "TestReset"


def digest(data):
    return hashlib.sha256(data).hexdigest()


@lru_cache(maxsize=1)
def fixture():
    raw = (FIXTURE / "fixture.json").read_bytes()
    row = json.loads(raw)[0]
    control = json.loads((FIXTURE / "results.json").read_bytes())
    ordered = json.loads((FIXTURE / "ordered-gate-results.json").read_bytes())
    if (
        row["instance_id"] != FIXTURE_ID
        or not control["complete"]
        or not ordered["complete"]
        or control["issue"] != FIXTURE_ID
        or ordered["fixture"] != FIXTURE_ID
        or digest(raw) != control["fixture_sha256"]
        or [case["native_status"] for case in ordered["cases"]]
        != [{"status": "completed", "resolved": False}, {"status": "completed", "resolved": True}]
    ):
        raise ValueError("Native controls are incomplete or disagree with the pinned fixture")
    return row, control, ordered


def legacy_binding():
    _, control, ordered = fixture()
    return {
        "instance_id": FIXTURE_ID,
        "source": "swe_smith",
        "dataset_revision": control["dataset_revision"],
        "base_commit": control["bug_commit_with_tests"],
        "agent_base_commit": control["issue_branch_head"],
        "image_id": control["private_grading_image_id"],
        "fixture_sha256": control["fixture_sha256"],
        "harness_revision": control["harness_revision"],
        "plugin_sha256": ordered["plugin_sha256"],
        "gate_spec_sha256": ordered["gate_spec_sha256"],
    }


FAMILY = ROOT / "private_record/phase1/mixed-rl/software/prettytable"


def asset_dir(iid):
    if not iid or not all(c.isalnum() or c in "._-" for c in iid) or iid.startswith("."):
        raise ValueError("Invalid Smith task ID")
    return (FAMILY if iid.startswith("prettytable__prettytable.ca90b055.") else FAMILY.parent / "smith-fixtures") / iid


def control_directory(fixture_dir):
    """Keep default receipts at their legacy paths and isolate other grader allocations."""
    cpus = patch_cpus()
    guest = guest_cpus()
    if guest != 4:
        return fixture_dir / f"controls-{cpus}cpu-{guest}vcpu"
    return fixture_dir if cpus == 2 else fixture_dir / f"controls-{cpus}cpu"


def grading_binding(pin):
    cpus = patch_cpus()
    if cpus == 2:
        return pin
    resources = {"cpus": cpus, "memory_gib": patch_memory_gib(cpus)}
    guest = guest_cpus()
    if guest != 4:
        resources["guest_cpus"] = guest
    return {**pin, "grading_resources": resources}


def bundle_for(iid):
    path = asset_dir(iid)
    return (FAMILY if path.parent == FAMILY else path) / "fixture.bundle"


def staged(iid):
    path = asset_dir(iid)
    raw = (path / "fixture.json").read_bytes()
    pin = json.loads((path / "binding.json").read_bytes())
    row = json.loads(raw)[0]
    if (
        row["instance_id"] != iid
        or pin["instance_id"] != iid
        or digest(raw) != pin["fixture_sha256"]
        or digest(bundle_for(iid).read_bytes()) != pin["branch_bundle_sha256"]
    ):
        raise ValueError("Prepared fixture changed since admission")
    return row, pin


def smith_gate_spec(row, pin):
    """Bind the required tests and native order for fixtures with order-dependent tests."""
    # Arrow validates all locale subclasses before the custom-locale test creates another one.
    native_order = (pin.get("instance_id"), pin.get("base_commit")) in (
        TENACITY_NATIVE_ORDER_CASE,
        ARROW_NATIVE_ORDER_CASE,
    )
    spec = {
        "fail_to_pass": row["FAIL_TO_PASS"],
        "pass_to_pass": row["PASS_TO_PASS"],
        "order_verified": not native_order,
    }
    if (pin.get("instance_id"), pin.get("base_commit"), pin.get("fixture_sha256"), pin.get("image_id")) == AUTOGRAD_AVX2_CASE:
        spec["observe_autograd_xdist"] = True
    return json.dumps(spec).encode()


def native_inputs(iid):
    row, pin = staged(iid)
    # This downloader bug changes pytest IDs at collection time. The upstream manifest
    # lists each of eleven cases twice, with None on the broken checkout and a DICOM
    # path on the repaired checkout. Require the concrete file variant for a pass.
    if pin["fixture_sha256"] == "239f8292844b12ed51b4955a4e332013e94edc865327d8ebe0161d97aef3e710":
        row = {**row, "FAIL_TO_PASS": [node for node in row["FAIL_TO_PASS"] if "[None-data" not in node]}
    if (iid, pin.get("base_commit"), pin["fixture_sha256"], pin.get("image_id")) == AUTOGRAD_AVX2_CASE:
        # Use NumPy's baseline tanh path under the emulated CPU.
        pin = {**pin, "numpy_disable_cpu_features": "AVX2"}
    if (pin.get("public_image"), pin.get("image_id")) == MODIN_RAY_IMAGE:
        pin = {**pin, "runtime_setup": MODIN_PATCH_CPUS_SETUP}
    if (pin.get("public_image"), pin.get("image_id")) == PYDANTIC_UV_IMAGE:
        pin = {**pin, "runtime_setup": PYDANTIC_UV_SETUP}
    if (iid, pin.get("base_commit")) in DVC_CELERY_CASES:
        pin = {**pin, "runtime_setup": DVC_CELERY_SETUP}
    spec = smith_gate_spec(row, pin)
    base = legacy_binding()
    return row, grading_binding(
        {**base, "image_id": fixture()[1]["loaded_daemon_image_id"], **pin, "gate_spec_sha256": digest(spec)}
    )


def deleted_actor_sources(iid, row, pin):
    """Confirm that the test-hiding commit deleted an apparent Python implementation file."""
    inline = smith_inline_f2p_paths(row)
    repo = asset_dir(iid) / "branches.git"
    if not inline or not repo.is_dir():
        return []
    removed = subprocess.check_output(
        [
            "git",
            "--git-dir=" + str(repo),
            "diff",
            "--diff-filter=D",
            "--name-only",
            "-z",
            pin["base_commit"],
            pin["agent_base_commit"],
            "--",
        ],
        timeout=15,
        text=True,
    )
    return sorted(inline.intersection(removed.split("\0")))


def has_controls(iid):
    path = control_directory(asset_dir(iid)) / "controls.json"
    if not path.is_file():
        return False
    receipt = json.loads(path.read_bytes())
    row, expected = native_inputs(iid)
    if receipt["binding"] != expected or deleted_actor_sources(iid, row, expected):
        return False
    task = {"id": iid, "source": "swe_smith", "env": {"dataset_revision": expected["dataset_revision"]}}
    for label, score, patch_hash in (
        ("negative", 0.0, digest(b"")),
        ("positive", 1.0, expected["positive_diff_sha256"]),
    ):
        data = (path.parent / (label + ".json")).read_bytes()
        if digest(data) != receipt[label + "_sha256"]:
            return False
        evidence = json.loads(data)
        log = path.parent / f"logs-{label}/run_instance.log"
        if (
            evidence["patch_sha256"] != patch_hash
            or not software_evidence.completed_within_test_limit(evidence["report"], log)
            or adjudicate(task, evidence) != score
        ):
            return False
    return True


def restore_verified_controls(task):
    """Recover both calibration receipts from completed source-native runs."""
    if task["source"] == "swe_gym":
        from competition.gemma12b.mixed_rl import software_gym

        return software_gym.restore_verified_controls(task)
    if task["source"] != "swe_smith":
        return False
    fixture_dir = asset_dir(task["id"])
    folder = control_directory(fixture_dir)
    if not (folder / "logs-negative/native-receipt.json").is_file():
        return False
    _, pin = native_inputs(task["id"])
    saved = software_evidence.recover_control_evidence(task, folder, fixture_dir / "positive.diff", pin, adjudicate)
    if not saved:
        return False
    for label, data in saved.items():
        atomic(folder / (label + ".json"), data)
    atomic(
        folder / "controls.json", canonical({"binding": pin, **{k + "_sha256": digest(v) for k, v in saved.items()}})
    )
    return has_controls(task["id"])


def is_ready(task):
    """Recheck current native controls; a materialized pool can predate on-demand admission."""
    try:
        if task["source"] == "swe_gym":
            from competition.gemma12b.mixed_rl import software_gym

            return software_gym.has_controls(task["id"])
        return task["source"] == "swe_smith" and has_controls(task["id"])
    except (KeyError, OSError, ValueError, TypeError):
        return False


def grade(task, evidence):
    """Return raw 0/1 from controller-owned evidence or raise if the case remains ungradeable."""
    if not is_ready(task):
        raise ValueError("Native controls pending for this instance")
    if task["source"] == "swe_gym":
        from competition.gemma12b.mixed_rl import software_gym

        return software_gym.verdict(task, evidence)
    return adjudicate(task, evidence, calibrated_candidate=True)


def observed_skips(report):
    gate = report["gate"]
    if gate.get("exitstatus") != 0 or gate.get("decision") != "native_full_suite":
        return set()
    return {
        name
        for name, phases in gate["observed"].items()
        if phases == {"setup": "passed", "call": "skipped", "teardown": "passed"}
    }


def gold_skips(iid, binding):
    path = control_directory(asset_dir(iid)) / "logs-positive/native-receipt.json"
    if not path.exists():
        return set()
    gold = json.loads(path.read_bytes())
    if (
        gold.get("binding") != binding
        or gold.get("patch_sha256") != binding["positive_diff_sha256"]
        or gold.get("status") != "completed"
        or gold.get("native", {}).get("resolved") is not True
        or gold.get("gate", {}).get("spec_sha256") != binding["gate_spec_sha256"]
    ):
        return set()
    return observed_skips(gold)


def matched_control_failure(iid, pin, required, report, candidate_patch=""):
    def typed(record):
        actual = record.get("actual_failures", {})
        if (
            not software_evidence.typed_observer(actual.get("plugin_sha256"))
            or actual.get("spec_sha256") != pin["gate_spec_sha256"]
            or actual.get("exitstatus") != 1
        ):
            return {}
        return {k: v for k, v in actual.get("local_error_types", {}).items() if k in actual.get("call_failures", {})}

    candidate = typed(report)
    if not candidate:
        return False
    folder = control_directory(asset_dir(iid))
    files = [folder / ("logs-" + tag) / "native-receipt.json" for tag in ("negative", "positive")]
    if not all(path.exists() for path in files):
        return False
    neg, gold = [json.loads(p.read_bytes()) for p in files]
    for ref, sha, resolved in ((neg, digest(b""), False), (gold, pin["positive_diff_sha256"], True)):
        if (
            ref.get("binding") != pin
            or ref.get("patch_sha256") != sha
            or ref.get("status") != "completed"
            or ref.get("native", {}).get("resolved") is not resolved
            or ref.get("gate", {}).get("spec_sha256") != pin["gate_spec_sha256"]
        ):
            return False
    base = typed(neg)
    nodes = required & set(report["native"]["tests_status"]["FAIL_TO_PASS"]["failure"])
    nodes &= set(neg["native"]["tests_status"]["FAIL_TO_PASS"]["failure"])
    nodes &= set(gold["native"]["tests_status"]["FAIL_TO_PASS"]["success"])
    observed = gold["gate"].get("observed", {})
    phases_passed = {"setup": "passed", "call": "passed", "teardown": "passed"}
    if any(k in base and candidate.get(k) == base[k] and observed.get(k) == phases_passed for k in nodes):
        return True
    node = PARSIMONIOUS_EQUALITY_NODE
    return (
        (iid, pin.get("base_commit")) == PARSIMONIOUS_EQUALITY_CASE
        and node in nodes
        and observed.get(node) == phases_passed
        and base.get(node) == "builtins.AssertionError"
        and candidate.get(node) == "builtins.RecursionError"
        and report["actual_failures"]["call_failures"].get(node) == "RecursionError"
        and "\ndiff --git a/parsimonious/expressions.py b/parsimonious/expressions.py\n" in "\n" + candidate_patch
    )


def removed_import_name(repo, pin, node, failure, patch):
    """Match an unchanged official test and its edited module to the pinned preimage."""
    source, symbol = failure["source"], failure["symbol"]
    if not symbol.isidentifier() or not re.fullmatch(r"[a-f0-9]{40}", failure["test_blob"]):
        return False
    test = subprocess.run(
        ["git", "--git-dir=" + str(repo), "rev-parse", "--verify", pin["base_commit"] + ":" + node],
        capture_output=True,
        timeout=15,
    )
    if test.returncode or test.stdout.decode().strip() != failure["test_blob"]:
        return False
    return removed_module_attribute(
        repo, pin, patch, {"source": source, "symbol": symbol, "blob": failure["source_blob"]}
    )


def declared_module_names(code):
    names = set()
    for stmt in ast.parse(code).body:
        if isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(stmt.name)
        elif isinstance(stmt, ast.Assign):
            names.update(target.id for target in stmt.targets if isinstance(target, ast.Name))
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            names.add(stmt.target.id)
    return names


def removed_module_attribute(repo, pin, patch, failure):
    source, symbol, blob = (failure[k] for k in ("source", "symbol", "blob"))
    if not symbol.isidentifier() or not re.fullmatch(r"[a-f0-9]{40}", blob):
        return False
    sources = software_syntax.reconstructed_python(repo, pin, patch, source, blob)
    if sources is None:
        return False
    try:
        before, after = (declared_module_names(code) for code in sources)
    except (SyntaxError, ValueError):
        return False
    return symbol in before - after


def candidate_collection_failure(iid, evidence):
    """Verify a collection failure that the calibrated model patch demonstrably caused."""
    report = evidence["report"]
    actual = report.get("actual_failures", {})
    pin = report["binding"]
    errors = actual.get("collection_attribute_errors", {})
    imports = actual.get("collection_missing_classes", {})
    syntax = actual.get("collection_syntax_errors", {})
    missing = actual.get("collection_missing_module_attributes", {})
    type_errors = actual.get("collection_new_test_type_errors", {})
    trio_warnings = actual.get("collection_new_test_trio_warnings", {})
    if (
        report["native"].get("resolved") is not False
        or report["gate"].get("exitstatus") != 2
        or actual.get("exitstatus") != 2
        or actual.get("plugin_sha256")
        not in (
            software_evidence.COLLECTION_PLUGIN_SHA256,
            software_evidence.IMPORT_PLUGIN_SHA256,
            *software_evidence.SYNTAX_PLUGIN_HASHES,
        )
        or actual.get("spec_sha256") != pin["gate_spec_sha256"]
        or sum(bool(failures) for failures in (errors, imports, syntax, missing, type_errors, trio_warnings)) != 1
    ):
        return False
    if (missing or type_errors) and actual["plugin_sha256"] not in (
        software_evidence.MODULE_ATTRIBUTE_PLUGIN_SHA256,
        *software_evidence.TRIO_COLLECTION_PLUGIN_HASHES,
    ):
        return False
    if trio_warnings and actual["plugin_sha256"] not in software_evidence.TRIO_COLLECTION_PLUGIN_HASHES:
        return False
    repo = asset_dir(iid) / "branches.git"
    if not repo.is_dir():
        return False
    if imports:
        if actual["plugin_sha256"] not in (
            software_evidence.IMPORT_PLUGIN_SHA256,
            *software_evidence.SYNTAX_PLUGIN_HASHES,
        ):
            return False
        failed_files = {
            k.split("::", 1)[0]
            for group in ("FAIL_TO_PASS", "PASS_TO_PASS")
            for k in report["native"]["tests_status"][group]["failure"]
        }
        return any(
            node in failed_files
            and re.fullmatch(r"(?:[A-Za-z0-9_-]+/)*(?:test_[A-Za-z0-9_-]+|[A-Za-z0-9_-]+_test)\.py", node)
            and removed_import_name(repo, pin, node, failure, evidence["patch"])
            for node, failure in imports.items()
        )
    common = syntax or missing
    if common:
        # A single broken import can interrupt every test file that loads the changed module.
        detail = next(iter(common.values()))
        if any(v != detail for v in common.values()):
            return False
        files = common.keys()
    else:
        candidates = errors or type_errors or trio_warnings
        if len(candidates) != 1:
            return False
        node, detail = next(iter(candidates.items()))
        if not re.fullmatch(r"(?:[A-Za-z0-9_-]+/)*(?:test_[A-Za-z0-9_-]+|[A-Za-z0-9_-]+_test)\.py", node):
            return False
        files = (node,)
    if common:
        if actual["plugin_sha256"] not in (
            software_evidence.IMPORT_PLUGIN_SHA256,
            *software_evidence.SYNTAX_PLUGIN_HASHES,
        ):
            return False
        failed_nodes = (
            k for group in ("FAIL_TO_PASS", "PASS_TO_PASS") for k in report["native"]["tests_status"][group]["failure"]
        )
        if not any(k.split("::", 1)[0] in files for k in failed_nodes):
            return False
        if missing:
            return removed_module_attribute(repo, pin, evidence["patch"], detail)
        if actual["plugin_sha256"] not in software_evidence.SYNTAX_PLUGIN_HASHES:
            return False
        return software_syntax.verified_source(
            repo,
            pin,
            evidence["patch"],
            detail["source"],
            detail["line"],
            "",
            detail["kind"],
            detail["reason"],
            observed_blob=detail["blob"],
        )
    blob = detail
    if not re.fullmatch(r"[a-f0-9]{40}", blob):
        return False
    header = (
        f"diff --git a/{node} b/{node}\nnew file mode 100644\nindex {'0' * 40}..{blob}\n--- /dev/null\n+++ b/{node}\n"
    )
    if "\n" + header not in "\n" + evidence["patch"]:
        return False
    listing = subprocess.run(
        ["git", "--git-dir=" + str(repo), "ls-tree", pin["base_commit"], "--", node], capture_output=True, timeout=15
    )
    return listing.returncode == 0 and not listing.stdout


def adjudicate(task, evidence, *, calibrated_candidate=False):
    """Validate a bound native receipt, including for the pre-admission controls themselves."""
    if task["source"] != "swe_smith":
        raise ValueError("This native adapter is for SWE-smith")
    row, expectation = native_inputs(task["id"])
    if task["env"]["dataset_revision"] != expectation["dataset_revision"]:
        raise ValueError("Task revision does not match the validated environment")
    patch_hash = digest(evidence["patch"].encode("utf-8"))
    if evidence["patch_sha256"] != patch_hash:
        raise ValueError("Final patch digest mismatch")
    report = evidence["report"]
    if report["binding"] != expectation or report["patch_sha256"] != patch_hash or report["status"] != "completed":
        raise ValueError("Mismatched or incomplete grader receipt")
    native, gate = report["native"], report["gate"]
    if (
        calibrated_candidate
        and not gate
        and report.get("pytest_bootstrap_trace")
        and native.get("resolved") is False
        and native.get("patch_exists")
    ):
        failed_required = set().union(
            *(
                set(row[group]).intersection(native["tests_status"][group]["failure"])
                for group in ("FAIL_TO_PASS", "PASS_TO_PASS")
            )
        )
        if software_syntax.verified(
            asset_dir(task["id"]) / "branches.git",
            expectation,
            failed_required,
            evidence["patch"],
            report.get("pytest_bootstrap_trace"),
        ):
            return 0.0
    go_tests = report.get("go_tests")
    if not native.get("patch_exists") or (go_tests is None and gate.get("spec_sha256") != expectation["gate_spec_sha256"]):
        raise ValueError("Missing required native evidence")
    required = {name: set(row[name]) for name in ("FAIL_TO_PASS", "PASS_TO_PASS")}
    if native.get("resolved") is True:
        for name, ids in required.items():
            result = native["tests_status"][name]
            passed = set(result["success"])
            missing = ids - passed
            if missing and name == "PASS_TO_PASS":
                missing -= observed_skips(report) & gold_skips(task["id"], expectation)
            if missing or passed - ids or result["failure"] or (
                go_tests is not None and any(go_tests.get(node) != "PASS" for node in ids)
            ):
                raise ValueError("Incomplete successful native report")
        return 1.0
    if go_tests is not None:
        explicit = {
            node
            for group, ids in required.items()
            for node in ids.intersection(native["tests_status"][group]["failure"])
            if go_tests.get(node) == "FAIL"
        }
        complete = go_tests.keys() == (required["FAIL_TO_PASS"] | required["PASS_TO_PASS"])
        # This empty control fails TestTree before a later test crashes its Go package.
        tree_control = (
            (task["id"], expectation.get("base_commit")) == RISTRETTO_TREE_CASE
            and not evidence["patch"]
            and "TestTree" in explicit & required["FAIL_TO_PASS"]
        )
        reset_control = (
            (task["id"], expectation.get("base_commit")) == BIGCACHE_RESET_CASE
            and not evidence["patch"]
            and report.get("isolated_go_failure") == BIGCACHE_RESET_TEST
            and BIGCACHE_RESET_TEST in explicit & required["FAIL_TO_PASS"]
        )
        if native.get("resolved") is False and explicit and (complete or tree_control or reset_control):
            return 0.0
        raise ValueError("No explicit required Go test failure")
    failed = gate.get("first_failure")
    if (
        native.get("resolved") is False
        and gate.get("decision") == "required_failure"
        and gate.get("exitstatus") == 1
        and gate.get("failure_exception") == "AssertionError"
        and not gate.get("fallback_reason")
        and failed in required["FAIL_TO_PASS"] | required["PASS_TO_PASS"]
        and gate["observed"].get(failed) == {"setup": "passed", "call": "failed", "teardown": "passed"}
    ):
        return 0.0
    observed = report.get("actual_failures", {})
    spec_hash = expectation["gate_spec_sha256"]
    actual = software_evidence.failures(observed, spec_hash)
    if (task["id"], expectation.get("base_commit")) == DVC_HYDRA_CASE:
        actual.update(
            software_evidence.typed_failures(
                observed, spec_hash, ("OverrideParseException", "hydra.errors.OverrideParseException")
            )
            & required["FAIL_TO_PASS"]
        )
    if (
        calibrated_candidate
        and (task["id"], expectation.get("base_commit")) == PDFMINER_JBIG2_CASE
        and PDFMINER_JBIG2_NODE in required["FAIL_TO_PASS"]
        and "\ndiff --git a/pdfminer/jbig2.py b/pdfminer/jbig2.py\n" in "\n" + evidence["patch"]
    ):
        actual.update(
            software_evidence.typed_failures(observed, spec_hash, ("error", "struct.error")) & {PDFMINER_JBIG2_NODE}
        )
    if native.get("resolved") is False and any(
        actual.intersection(required[key], native["tests_status"][key]["failure"]) for key in required
    ):
        return 0.0
    if native.get("resolved") is False and matched_control_failure(
        task["id"], expectation, required["FAIL_TO_PASS"], report, evidence["patch"] if calibrated_candidate else ""
    ):
        return 0.0
    if calibrated_candidate and candidate_collection_failure(task["id"], evidence):
        return 0.0
    raise ValueError("No confirmed required assertion failure or complete native pass")
