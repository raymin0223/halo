"""Run the approved Smith native fixture via a private guest Docker socket."""

# Native plugins and their incompatible SWE harnesses are imported only in their isolated worker.
# ruff: noqa: PLC0415

import argparse
import io
import json
import os
import re
import shlex
import sys
import tarfile
import time
import uuid
from functools import partial
from pathlib import Path
from unittest.mock import patch

from competition.gemma12b.mixed_rl import software_evidence, software_offline_data, software_selection, software_syntax
from competition.gemma12b.mixed_rl.software_limits import (
    MODIN_PATCH_CPUS_SETUP,
    NATIVE_TEST_SECONDS,
    modin_patch_environment,
    patch_cpus,
)
from competition.gemma12b.mixed_rl.software_reward import (
    BIGCACHE_RESET_CASE,
    BIGCACHE_RESET_TEST,
    DVC_CELERY_SETUP,
    FAMILY,
    FIXTURE,
    FIXTURE_ID,
    PYDANTIC_UV_SETUP,
    ROOT,
    adjudicate,
    asset_dir,
    bundle_for,
    control_directory,
    deleted_actor_sources,
    digest,
    fixture,
    grade,
    has_controls,
    native_inputs,
    smith_gate_spec,
)

GO_CONTROL_START = ">>>>> Begin isolated Go control"
GO_CONTROL_END = ">>>>> End isolated Go control"


def unique_pytest_files(get_test_cmd, prefix, instance, f2p_only=False):
    """Remove repeated file arguments from SWE-smith's native pytest command."""
    command, paths = get_test_cmd(instance, f2p_only=f2p_only)
    if not paths or not re.search(r"(?:^|[ /;])pytest(?: |$)", prefix):
        return command, paths
    # Custom profiles may return selectors or shell expressions instead of file arguments.
    names = list(map(str, paths))
    if command != prefix + " " + " ".join(names) or not all(name.endswith(".py") for name in names):
        return command, paths
    unique = list(dict.fromkeys(paths))
    return prefix + " " + " ".join(map(str, unique)), unique


def pydantic_test_command(get_test_cmd, prefix, instance, f2p_only=False):
    """Reuse the pinned image's editable environment when its lock and project are unchanged."""
    command, paths = unique_pytest_files(get_test_cmd, prefix, instance, f2p_only=f2p_only)
    uv_run = "/root/.local/bin/uv run "
    if not command.startswith(uv_run + "pytest "):
        raise ValueError("Expected the pinned Smith Pydantic test command")
    pyproject = "'98e2375e16620845f948837d8f51fd89f6518b47b7bf2a0b5119d6d8fe682e2f  pyproject.toml'"
    lock = "'dce9a72079fc7affe3fb3a17bfeaefecce2096b8861030cd80856abdd7e352d6  uv.lock'"
    check = shlex.quote(
        "from importlib.metadata import version; from importlib.util import find_spec; from pathlib import Path; "
        "assert version('pydantic-core') == '2.30.0'; "
        "assert Path(find_spec('pydantic').origin).resolve().parent == Path('/testbed/pydantic')"
    )
    offline = command.replace(uv_run, uv_run + "--no-sync --offline ", 1)
    return (
        f"if printf '%s\\n' {pyproject} {lock} | sha256sum --check --status; then\n"
        f"  /testbed/.venv/bin/python -c {check} || "
        "{ echo 'Pydantic stock environment requirements are not satisfied' >&2; exit 1; }\n"
        f"  {offline}\n"
        f"else\n  {command}\nfi",
        paths,
    )


def dvc_celery_test_command(get_test_cmd, prefix, instance, f2p_only=False):
    """Keep the native selectors and capture the exception from the failed control."""
    command, paths = unique_pytest_files(get_test_cmd, prefix, instance, f2p_only=f2p_only)
    return command.replace(" --tb=no", " --tb=long", 1), paths


def smith_python_path(observer_paths, image_path, runtime_setup):
    paths = [*observer_paths, *image_path.split(":")]
    if runtime_setup == DVC_CELERY_SETUP:
        # DVC invokes its CLI from a temporary repo containing a test script named copy.py.
        paths = [part for part in paths if part]
    return ":".join(paths)


def go_reset_control_command(get_test_cmd, instance, f2p_only=False):
    """Observe the required test before another parallel test can abort its package."""
    command, paths = get_test_cmd(instance, f2p_only=f2p_only)
    if command != "go test -v ./..." or f2p_only:
        raise ValueError("Expected BigCache's pinned full Go suite")
    return (
        f": '{GO_CONTROL_START}'; go test -v -run '^{BIGCACHE_RESET_TEST}$' ./queue; : '{GO_CONTROL_END}'; {command}",
        paths,
    )


def run(iid, patch_path, output_path, *, control_run=False, select_required=False):
    if not control_run and not has_controls(iid):
        raise ValueError("Fixture controls pending")
    # The launcher forwards the guest's Docker daemon. Never use the host/default Docker daemon.
    if not os.environ.get("DOCKER_HOST", "").startswith("unix:///tmp/halo-swe-"):
        raise ValueError("Private guest Docker socket required")
    sys.path.insert(0, str(FIXTURE))
    from profile_metadata import install_public_metadata

    from competition.gemma12b.mixed_rl.software_limits import GradingDeadline, bounded_run

    if asset_dir(iid).parent == FAMILY:
        install_public_metadata()
    else:
        import urllib.request

        _, pin = native_inputs(iid)
        metadata_bytes = (asset_dir(iid) / "profile.json").read_bytes()
        if digest(metadata_bytes) != pin["profile_sha256"]:
            raise ValueError("Public profile metadata changed")

        def offline_profile(req, *args, **kwargs):
            url = req.full_url if isinstance(req, urllib.request.Request) else str(req)
            if url.casefold() != ("https://api.github.com/repos/" + pin["upstream_repo"]).casefold():
                raise ValueError("Unexpected native profile metadata request")
            return io.BytesIO(metadata_bytes)

        urllib.request.urlopen = offline_profile
    from swebench.harness.constants import KEY_MODEL, KEY_PREDICTION, LOG_REPORT, RUN_EVALUATION_LOG_DIR
    from swesmith.harness import utils
    from swesmith.harness.eval import run_evaluation
    from swesmith.harness.grading import read_test_output
    from swesmith.profiles.golang import GoProfile

    import docker
    from docker.models.containers import Container, ContainerCollection

    _, control, _ = fixture()
    row, expected = native_inputs(iid)
    if not control_run:
        select_required = patch_cpus() == 2 and software_selection.approved(asset_dir(iid), expected)
    if select_required and (patch_cpus() != 2 or expected.get("fixture_sha256") != software_selection.FIXTURE):
        raise ValueError("Uncalibrated required-test selector")
    patch_text = patch_path.read_bytes().decode("utf-8")
    from swesmith.profiles import registry

    image_name = expected.get("public_image", control["public_image"])
    profile = registry.get_from_inst(row)
    isolated_go_control = (
        isinstance(profile, GoProfile) and (iid, expected.get("base_commit")) == BIGCACHE_RESET_CASE and not patch_text
    )
    test_command = (
        partial(go_reset_control_command, profile.get_test_cmd)
        if isolated_go_control
        else partial(unique_pytest_files, profile.get_test_cmd, profile.test_cmd)
    )
    if expected.get("runtime_setup") == PYDANTIC_UV_SETUP:
        test_command = partial(pydantic_test_command, profile.get_test_cmd, profile.test_cmd)
    elif control_run and expected.get("runtime_setup") == DVC_CELERY_SETUP:
        test_command = partial(dvc_celery_test_command, profile.get_test_cmd, profile.test_cmd)
    upstream_timeout = profile.timeout
    profile.timeout = NATIVE_TEST_SECONDS
    if profile.image_name.split("/", 1)[-1] != image_name.split("/", 1)[-1] or profile._is_repo_private():
        raise ValueError("Registry profile does not match pinned public image")
    native_image = docker.from_env().images.get(image_name + ":i-was-a-digest")
    if native_image.attrs["RootFS"]["Layers"] != expected.get(
        "rootfs_diff_ids", control["verified_image_diff_ids"]
    ) or (asset_dir(iid).parent == FAMILY and native_image.id != expected["image_id"]):
        raise ValueError("Private grading image changed")
    native_image.tag(profile.image_name, "latest")
    plugin = (ROOT / "competition/gemma12b/swe_rl_pytest_gate.py").read_bytes()
    spec = smith_gate_spec(row, expected)
    if digest(plugin) != expected["plugin_sha256"] or digest(spec) != expected["gate_spec_sha256"]:
        raise ValueError("Required-test gate differs from its controls")
    observer = software_evidence.PLUGIN.read_bytes()
    files = [
        ("swe_rl_pytest_gate.py", plugin),
        ("halo-swe-gate-spec.json", spec),
        ("software_pytest_evidence.py", observer),
    ]
    python_paths = ["/opt"]
    for wheel, field, _, pinned in software_offline_data.smith_wheels(asset_dir(iid), expected):
        if field in expected:
            wheel_data = wheel.read_bytes()
            if expected[field] != pinned or digest(wheel_data) != pinned:
                raise ValueError(f"Hash mismatch for {wheel.name}")
            files.append((wheel.name, wheel_data))
            python_paths.append("/opt/" + wheel.name)
    if select_required:
        files.append(("software_pytest_required.py", software_selection.PLUGIN.read_bytes()))
    files.append(("halo-prettytable.bundle", bundle_for(iid).read_bytes()))
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w") as tar:
        for name, body in files:
            item = tarfile.TarInfo(name)
            item.size = len(body)
            tar.addfile(item, io.BytesIO(body))
    offline = None
    if "offline_data_sha256" in expected:
        offline = asset_dir(iid) / "offline-data.tar"
        if software_offline_data.file_digest(offline) != expected["offline_data_sha256"]:
            raise ValueError("Pinned offline data archive changed")
    original_env = dict(item.split("=", 1) for item in native_image.attrs["Config"]["Env"] if "=" in item)
    original_create, original_cleanup = ContainerCollection.create, utils.cleanup_container
    gate, actual = {}, {}

    def create(collection, *args, **kwargs):
        kwargs["environment"] = {
            **kwargs.get("environment", {}),
            "PYTEST_ADDOPTS": original_env.get("PYTEST_ADDOPTS", "")
            + " -p swe_rl_pytest_gate -p software_pytest_evidence"
            + (" -p software_pytest_offline" if offline else "")
            + (" -p software_pytest_required" if select_required else "")
            + (" --hypothesis-profile=ci" if expected.get("hypothesis_profile") == "ci" else ""),
            "PYTHONPATH": smith_python_path(python_paths, original_env.get("PYTHONPATH", ""), expected.get("runtime_setup")),
            "HALO_SWE_GATE_SPEC": "/opt/halo-swe-gate-spec.json",
            "HALO_SWE_GATE_REPORT": "/tmp/halo-swe-gate-result.json",
        }
        if features := expected.get("numpy_disable_cpu_features"):
            kwargs["environment"]["NPY_DISABLE_CPU_FEATURES"] = features
        if expected.get("runtime_setup") == MODIN_PATCH_CPUS_SETUP:
            kwargs["environment"].update(modin_patch_environment(original_env))
        container = original_create(collection, *args, **kwargs)
        if not container.put_archive("/opt", archive.getvalue()):
            raise RuntimeError("Failed to deploy required-test gate")
        if offline:
            with offline.open("rb") as data:
                if not container.put_archive("/opt", data):
                    raise RuntimeError("Failed to install upstream offline test data")
        return container

    start_container = Container.start

    def start(container, *args, **kwargs):
        result = start_container(container, *args, **kwargs)
        for argv in (
            ["git", "remote", "set-url", "origin", "/opt/halo-prettytable.bundle"],
            ["git", "fetch", "origin", "+refs/heads/" + iid + ":refs/remotes/origin/" + iid],
        ):
            command = container.exec_run(argv, workdir="/testbed")
            if command.exit_code:
                raise ValueError("Unable to stage pinned issue branch")
        refs = container.exec_run(
            ["git", "rev-parse", "refs/remotes/origin/" + iid, "refs/remotes/origin/" + iid + "^"], workdir="/testbed"
        )
        if refs.exit_code or refs.output.decode().splitlines() != [
            expected["agent_base_commit"],
            expected["base_commit"],
        ]:
            raise ValueError("Isolated fixture commits do not match")
        return result

    def capture(client, container, *args, **kwargs):
        try:
            if container is not None:
                gate.update(software_evidence.get_json(container, "/tmp/halo-swe-gate-result.json"))
                actual.update(software_evidence.actual(container, digest(observer)))
        finally:
            original_cleanup(client, container, *args, **kwargs)

    run_id = "mixed-" + uuid.uuid4().hex
    pred = {"instance_id": row["instance_id"], KEY_MODEL: "policy", KEY_PREDICTION: patch_text}
    try:
        with (
            patch.object(registry, "get_from_inst", return_value=profile),
            patch.object(profile, "get_test_cmd", test_command),
            patch.object(ContainerCollection, "create", create),
            patch.object(Container, "start", start),
            patch.object(utils, "cleanup_container", capture),
        ):
            status = bounded_run(
                run_evaluation,
                pred,
                row.copy(),
                run_id,
                f2p_only=False,
                is_gold=False,
            )
    except GradingDeadline:
        software_evidence.preserve_case_deadline(
            run_id,
            RUN_EVALUATION_LOG_DIR / run_id / iid,
            output_path.parent / ("logs-" + output_path.stem),
            expected,
            patch_path.read_bytes(),
        )
        raise
    if status["status"] != "completed":
        if control_run or status["status"] == "timeout":
            software_evidence.preserve(
                RUN_EVALUATION_LOG_DIR / run_id / iid,
                output_path.parent / ("logs-" + output_path.stem),
                {
                    **status,
                    "binding": expected,
                    "patch_sha256": digest(patch_text.encode()),
                    "upstream_timeout": upstream_timeout,
                    "source_timeout": profile.timeout,
                },
            )
        raise RuntimeError(f"Native grading incomplete: {status['status']}")
    logs = RUN_EVALUATION_LOG_DIR / run_id / row["instance_id"]
    native = json.loads((logs / LOG_REPORT).read_bytes())
    patch_hash = digest(patch_text.encode())
    report = {"binding": expected, "patch_sha256": patch_hash, "native": native, "gate": gate, "status": "completed"}
    if isinstance(profile, GoProfile):
        output, found = read_test_output(logs / "test_output.txt")
        required = set(row["FAIL_TO_PASS"]) | set(row["PASS_TO_PASS"])
        report["go_tests"] = software_evidence.go_test_outcomes(output, required) if found else {}
        if found and isolated_go_control:
            start, end = f"+ : '{GO_CONTROL_START}'", f"+ : '{GO_CONTROL_END}'"
            if output.count(start) == output.count(end) == 1:
                isolated, separator, _ = output.split(start, 1)[1].partition(end)
                observed = software_evidence.go_test_outcomes(isolated, {BIGCACHE_RESET_TEST})
                if separator and observed.get(BIGCACHE_RESET_TEST) == "FAIL":
                    report["go_tests"].update(observed)
                    report["isolated_go_failure"] = BIGCACHE_RESET_TEST
    elif not gate and native.get("resolved") is False:
        trace = software_syntax.bootstrap_trace(logs / "test_output.txt")
        if trace:
            report["pytest_bootstrap_trace"] = trace
    report.update(upstream_timeout=upstream_timeout, source_timeout=profile.timeout, actual_failures=actual)
    if select_required:
        report["required_only_selector_sha256"] = digest(software_selection.PLUGIN.read_bytes())
    if control_run:
        software_evidence.preserve(
            RUN_EVALUATION_LOG_DIR / run_id / row["instance_id"],
            output_path.parent / ("logs-" + output_path.stem),
            report,
        )
    evidence = {"patch": patch_text, "patch_sha256": patch_hash, "report": report}
    task = {
        "id": row["instance_id"],
        "source": "swe_smith",
        "env": {"fixture_status": "native_controls_passed", "dataset_revision": control["dataset_revision"]},
    }
    try:
        raw = (adjudicate if control_run else grade)(task, evidence)
    except ValueError:
        if not control_run:
            software_evidence.preserve(
                RUN_EVALUATION_LOG_DIR / run_id / iid, output_path.parent / ("logs-" + output_path.stem), report
            )
        raise
    tmp = output_path.with_name(output_path.name + "." + uuid.uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(evidence) + "\n")
    tmp.replace(output_path)
    print(json.dumps({"instance_id": row["instance_id"], "patch_sha256": patch_hash, "raw_reward": raw}))  # noqa: T201


def calibrate(iid):
    fixture_dir = asset_dir(iid)
    dest = control_directory(fixture_dir)
    row, expected = native_inputs(iid)
    if missing := deleted_actor_sources(iid, row, expected):
        raise ValueError(f"Test removal deleted Python implementation files from the actor checkout: {missing}")
    dest.mkdir(exist_ok=True)
    started = time.monotonic()
    for label, patch_file in (
        ("positive", fixture_dir / "positive.diff"),
        ("negative", (FAMILY if fixture_dir.parent == FAMILY else fixture_dir) / "empty.diff"),
    ):
        run(iid, patch_file, dest / (label + ".json"), control_run=True)
    summary = {"binding": expected, "wall_seconds": time.monotonic() - started}
    for label, wanted in (("negative", 0.0), ("positive", 1.0)):
        data = (dest / (label + ".json")).read_bytes()
        evidence = json.loads(data)
        task = {"id": iid, "source": "swe_smith", "env": {"dataset_revision": expected["dataset_revision"]}}
        if adjudicate(task, evidence) != wanted:
            raise ValueError(f"Unexpected {label} control result")
        summary[label + "_sha256"] = digest(data)
    target = dest / "controls.json"
    tmp = dest / ("controls-" + uuid.uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(summary, indent=2) + "\n")
    tmp.replace(target)
    if not has_controls(iid):
        raise ValueError("Controls did not validate after persistence")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("patch", type=Path, nargs="?")
    parser.add_argument("receipt", type=Path, nargs="?")
    parser.add_argument("--instance", default=FIXTURE_ID)
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--verify-required-selection", action="store_true")
    args = parser.parse_args()
    if args.verify_required_selection:
        if patch_cpus() != 2:
            raise ValueError("The optional required-test comparison uses the 2-CPU grader")
        if not has_controls(args.instance):
            raise ValueError("Complete full native controls before comparing selectors")
        row, pin = native_inputs(args.instance)
        software_selection.verify(asset_dir(args.instance), row, pin, run)
    elif args.controls:
        calibrate(args.instance)
    elif args.patch is not None and args.receipt is not None:
        run(args.instance, args.patch, args.receipt)
    else:
        parser.error("Supply PATCH RECEIPT or --controls")
