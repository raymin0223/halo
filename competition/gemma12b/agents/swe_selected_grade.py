"""Apply the existing Sphinx-9711 named-pytest adjudication to a completed OpenHands-50 run."""

import argparse
import dataclasses
import hashlib
import json
import os
import re
from importlib.metadata import version
from pathlib import Path

from swe import HARNESS_VERSION, write_json
from swe_workspace import IMAGE_SHA, docker_client
from swebench.harness.grading import get_eval_report, get_logs_eval
from swebench.harness.run_evaluation import run_instance
from swebench.harness.test_spec.test_spec import make_test_spec

ISSUE = "sphinx-doc__sphinx-9711"
TEST = "tests/test_extension.py::test_needs_extensions"
COMMAND = "tox --current-env -epy39 -v -- tests/test_extension.py"
VERBOSE = "tox --current-env -epy39 -v -- -vv -rA tests/test_extension.py"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def issue(path):
    (item,) = [r for line in path.read_bytes().splitlines() if (r := json.loads(line))["instance_id"] == ISSUE]
    return item


def adjudicate(output):
    native = read(output / "scores.json")
    grade = read(output / "grading-protocol.json")
    prediction_file = output / "predictions.jsonl"
    if (
        version("swebench") != HARNESS_VERSION
        or grade["harness"] != HARNESS_VERSION
        or grade["predictions_sha256"] != sha(prediction_file)
        or sha(output / "grading-predictions.jsonl") != sha(prediction_file)
        or grade["dataset_sha256"] != sha(output / "grading-data.jsonl")
        or grade["weights_sha256"] != read(output / "protocol.json")["weights_sha256"]
    ):
        raise ValueError("Native SWE weights, predictions, package or grading dataset changed.")
    pred = issue(prediction_file)
    archive = output / "logs/run_evaluation" / grade["run_id"] / "gemma" / ISSUE
    reason = "native_resolved" if native["scores"][ISSUE] else "no_compact_passing_run"
    scores = dict(native["scores"])
    evidence = {"issue": ISSUE, "native_scores_sha256": sha(output / "scores.json"), "raw_outcome": scores[ISSUE]}
    if not scores[ISSUE] and pred["model_patch"] and (archive / "test_output.txt").is_file():
        raw = re.sub(r"\x1b\[[0-9;]*m", "", (archive / "test_output.txt").read_text())
        if re.search(r"\bcollected 1 item\b", raw) and re.search(r"=+ 1 passed\b", raw):
            dataset = issue(output / "grading-data.jsonl")
            spec = make_test_spec(dataset, namespace="swebench")
            report = get_eval_report(spec, pred, archive / "test_output.txt", True)
            if (
                spec.FAIL_TO_PASS != [TEST]
                or spec.PASS_TO_PASS
                or spec.eval_script_list.count(COMMAND) != 1
                or spec.eval_script.count(COMMAND) != 1
                or spec.eval_script.encode() != (archive / "eval.sh").read_bytes()
                or pred["model_patch"].encode() != (archive / "patch.diff").read_bytes()
                or read(archive / "report.json") != report
                or report[ISSUE]["resolved"]
            ):
                raise ValueError("Archived native Sphinx grading evidence differs from the submitted inputs.")
            statuses, parsed = get_logs_eval(spec, archive / "test_output.txt")
            if not parsed or TEST in statuses:
                raise ValueError("Unexpected Sphinx native parser status; inspect the original log.")
            named = dataclasses.replace(
                spec, eval_script_list=[VERBOSE if s == COMMAND else s for s in spec.eval_script_list]
            )
            diagnostics = output / "diagnostics/sphinx-9711-named-pytest"
            diagnostics.mkdir(parents=True, exist_ok=True)
            run_id = "selected-named-" + grade["run_id"]
            folder = diagnostics / "logs/run_evaluation" / run_id / "gemma" / ISSUE
            manifest = Path(__file__).with_name("swe_images.txt")
            if sha(manifest) != IMAGE_SHA:
                raise ValueError("Unexpected pinned SWE image manifest.")
            (line,) = [
                s for s in manifest.read_text().splitlines() if spec.instance_image_key in json.loads(s.split()[0])
            ]
            _, digests, image_id = line.split()
            if read(output / "patches" / f"{ISSUE}.json")["image_id"] != image_id:
                raise ValueError("Sphinx generator and native fixture images differ.")
            if not (folder / "report.json").exists():
                os.chdir(diagnostics)
                with docker_client() as client:
                    im = client.images.get(spec.instance_image_key)
                    if im.id != image_id or not set(json.loads(digests)) <= set(im.attrs["RepoDigests"]):
                        raise ValueError("Native fixture differs from the pinned Sphinx image.")
                    done = run_instance(named, pred, False, False, client, run_id, timeout=1800)
                    if not done["completed"]:
                        raise RuntimeError(f"Incomplete Sphinx named verification in {folder}")
            log = folder / "test_output.txt"
            verified = get_eval_report(spec, pred, log, True)
            status, ok = get_logs_eval(spec, log)
            if (
                not ok
                or status.get(TEST) not in {"PASSED", "FAILED"}
                or verified != read(folder / "report.json")
                or (folder / "patch.diff").read_bytes() != pred["model_patch"].encode()
                or (folder / "eval.sh").read_bytes() != named.eval_script.encode()
            ):
                raise RuntimeError(f"Named Sphinx result could not be verified in {folder}.")
            scores[ISSUE] = int(verified[ISSUE]["resolved"])
            evidence.update(
                {
                    "native_log_sha256": sha(archive / "test_output.txt"),
                    "candidate_sha256": sha(folder / "patch.diff"),
                    "test_patch_sha256": hashlib.sha256(dataset["test_patch"].encode()).hexdigest(),
                    "fixture_image_id": image_id,
                    "named_test": TEST,
                    "named_status": status[TEST],
                    "named_log_sha256": sha(log),
                    "named_report": str((folder / "report.json").relative_to(output)),
                    "named_report_sha256": sha(folder / "report.json"),
                }
            )
            reason = "named_pytest"
    evidence.update({"decision": reason, "selected_outcome": scores[ISSUE], "model_calls": 0})
    write_json(
        output / "adjudicated-scores.json",
        {"scores": scores, "metrics": {"resolved_rate": sum(scores.values()) / len(scores)}, "verification": evidence},
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    adjudicate(cli.parse_args().output.resolve(strict=True))
