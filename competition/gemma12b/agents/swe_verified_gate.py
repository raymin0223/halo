"""Run a native Verified fixture with optional evidence-backed termination on a required assertion."""

import argparse
import base64
import hashlib
import json
import logging
import re
import secrets
from functools import partial
from pathlib import Path

import swe_verified_django as django
import swe_verified_pytest as pytest_gate
from docker.errors import DockerException
from swe_workspace import IMAGE_SHA
from swebench.harness import run_evaluation
from swebench.harness.constants import RUN_EVALUATION_LOG_DIR
from swebench.harness.grading import get_logs_eval
from swebench.harness.test_spec.test_spec import make_test_spec

AGENTS = Path(__file__).resolve().parent
logger = logging.getLogger(__name__)


def signature():
    sources = [
        Path(__file__),
        AGENTS / "swe_verified_pytest.py",
        pytest_gate.SHARED,
        pytest_gate.PLUGIN,
        AGENTS / "swe_images.txt",
        AGENTS / "swe_verified_django.py",
        AGENTS / "swe_verified_unittest.py",
    ]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources if p.exists()}


def provider(spec):
    if pytest_gate.command(spec):
        return pytest_gate
    if django.command(spec):
        return django
    return None


def stamp(value):
    return hashlib.sha256(value.encode()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def fixture_matches(spec, client):
    path = AGENTS / "swe_images.txt"
    if hashlib.sha256(path.read_bytes()).hexdigest() != IMAGE_SHA:
        return False
    matches = [
        line.split()
        for line in path.read_text().splitlines()
        if spec.instance_image_key in json.loads(line.split()[0])
    ]
    if len(matches) != 1:
        return False
    _, digests, ident = matches[0]
    image = client.images.get(spec.instance_image_key)
    return image.id == ident and set(json.loads(digests)) <= set(image.attrs.get("RepoDigests", []))


def read_proof(log, marker):
    lines = [s[len(marker) :] for s in log.read_text(errors="replace").splitlines() if s.startswith(marker)]
    if len(lines) != 1 or len(lines[0]) > 8_000_000:
        return {}
    return json.loads(base64.b64decode(lines[0], validate=True))


class Inconclusive(Exception):
    """The instrumented output is insufficient to replace a full native attempt."""


def guarded_instance(
    native, spec, prediction, rm_image, force_rebuild, client, run_id, timeout, rewrite_reports=False
):
    args = (spec, prediction, rm_image, force_rebuild, client, run_id, timeout, rewrite_reports)
    handler = provider(spec)
    key = spec.instance_id
    model = prediction["model_name_or_path"].replace("/", "__")
    canonical = RUN_EVALUATION_LOG_DIR / run_id / model / key
    if (
        handler is None
        or rewrite_reports
        or force_rebuild
        or rm_image
        or (canonical / "report.json").is_file()
        or not prediction.get("model_patch")
    ):
        return native(*args)
    try:
        if not fixture_matches(spec, client):
            return native(*args)
    except (DockerException, KeyError, OSError, ValueError):
        return native(*args)
    required = set(spec.FAIL_TO_PASS) | set(spec.PASS_TO_PASS)
    marker = "HALOVERIFIED" + secrets.token_hex(12) + "_"
    diagnostic = run_id + "-probe-" + marker[12:36]
    temp = RUN_EVALUATION_LOG_DIR / diagnostic / model / key

    try:
        instrumented = handler.instrument(spec, marker)
        result = native(instrumented, prediction, False, False, client, diagnostic, timeout, False)
        log = temp / "test_output.txt"
        if not result.get("completed"):
            native_log = temp / "run_instance.log"
            text = native_log.read_text(errors="replace") if native_log.is_file() else ""
            rejection = re.search(r"(?m)^\d{4}-[^\n]*? - INFO - >>>>> Patch Apply Failed:$", text)
            timed_out = (
                log.is_file()
                and log.read_bytes().endswith(f"\n\nTimeout error: {timeout} seconds exceeded.".encode())
                and f"Test timed out after {timeout} seconds." in text
            )
            if rejection or timed_out:
                canonical.parent.mkdir(parents=True, exist_ok=True)
                temp.rename(canonical)
                return result
            raise Inconclusive
        if not log.is_file():
            raise Inconclusive
        proof = read_proof(log, marker)
        node = handler.verify(spec, prediction, log, proof)
        full = handler.complete(spec, log, proof)
        if not (node or full) or (node and handler is pytest_gate and not proof.get("native_prefix")):
            raise Inconclusive
        raw = json.loads((temp / "report.json").read_text())
        report = raw[key]
        if node and (report.get("resolved") is not False or node not in required):
            raise Inconclusive
        evidence = {
            "instance_id": key,
            "image": spec.instance_image_key,
            "native_eval_script_sha256": stamp(spec.eval_script),
            "prediction_sha256": stamp(prediction["model_patch"]),
            "mode": "native",
            "proof": proof,
            "source_sha256": signature(),
            "confirmed_failure": node,
            "native_log_sha256": hashlib.sha256(log.read_bytes()).hexdigest(),
        }
        if node:
            # The stock parser represents missing required cases as failures. Keep that exact report as
            # diagnostic evidence and publish *only observed* statuses to the per-issue report.
            status, valid = get_logs_eval(spec, log)
            if not valid or not report.get("patch_successfully_applied"):
                raise Inconclusive
            observed = set(proof["observed"]) & required
            coverage = {}
            for group, names in (("FAIL_TO_PASS", spec.FAIL_TO_PASS), ("PASS_TO_PASS", spec.PASS_TO_PASS)):
                judged = report["tests_status"][group]
                for outcome in ("success", "failure"):
                    judged[outcome] = [
                        k
                        for k in judged[outcome]
                        if k in observed and (k in status or (k == node and outcome == "failure"))
                    ]
                coverage[group] = [k for k in names if k not in set(judged["success"]) | set(judged["failure"])]
            (temp / "report.json").rename(temp / "partial-native-report.json")
            report["halo_verified_gate"] = {"confirmed_required_failure": node, "unobserved": coverage}
            write(temp / "report.json", raw)
        write(temp / "verified-gate-evidence.json", evidence)
        canonical.parent.mkdir(parents=True, exist_ok=True)
        temp.rename(canonical)
        return {"completed": True, "resolved": report["resolved"]}
    except (
        Inconclusive,
        DockerException,
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        AssertionError,
    ) as exc:
        logger.warning("Verified precheck for %s unavailable (%s), invoking the original suite", key, exc)
    result = native(*args)
    if canonical.is_dir():
        write(
            canonical / "verified-gate-fallback.json",
            {"probe_path": str(temp), "decision": "stock_full_suite", "timeout_seconds_per_invocation": timeout},
        )
    return result


def validate_saved(output, run_id, instances, predictions):
    """Verify a published shortcut or instrumented full report before a resumed aggregate uses it."""
    rows = {row["instance_id"]: row for row in instances}
    for pred in predictions:
        key = pred["instance_id"]
        folder = output / "logs/run_evaluation" / run_id / pred["model_name_or_path"].replace("/", "__") / key
        report_file = folder / "report.json"
        if not report_file.exists():
            continue
        report = json.loads(report_file.read_bytes())[key]
        evidence_file = folder / "verified-gate-evidence.json"
        if not evidence_file.exists() and "halo_verified_gate" not in report:
            continue
        proof_record = json.loads(evidence_file.read_bytes())
        spec = make_test_spec(rows[key], namespace="swebench")
        handler = provider(spec)
        log = folder / "test_output.txt"
        node = proof_record["confirmed_failure"]
        if (
            handler is None
            or proof_record["instance_id"] != key
            or proof_record["source_sha256"] != signature()
            or proof_record["prediction_sha256"] != stamp(pred["model_patch"])
            or proof_record["native_eval_script_sha256"] != stamp(spec.eval_script)
            or proof_record["native_log_sha256"] != hashlib.sha256(log.read_bytes()).hexdigest()
        ):
            raise ValueError(f"Verified gate identity changed for {key}")
        proof = proof_record["proof"]
        if node:
            if (
                handler.verify(spec, pred, log, proof) != node
                or report.get("resolved") is not False
                or report.get("halo_verified_gate", {}).get("confirmed_required_failure") != node
                or (handler is pytest_gate and not proof.get("native_prefix"))
            ):
                raise ValueError(f"Unsubstantiated Verified early negative for {key}")
        elif not handler.complete(spec, log, proof):
            raise ValueError(f"Incomplete instrumented full report for {key}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("dataset_name", "predictions_path", "run_id"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--instance_ids", nargs="+")
    parser.add_argument("--max_workers", type=int, required=True)
    parser.add_argument("--timeout", type=int, required=True)
    args = parser.parse_args()
    run_evaluation.run_instance = partial(guarded_instance, run_evaluation.run_instance)
    run_evaluation.main(
        **vars(args),
        split="test",
        force_rebuild=False,
        cache_level="env",
        clean=False,
        open_file_limit=4096,
        namespace="swebench",
        rewrite_reports=False,
        modal=False,
    )
