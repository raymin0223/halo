"""Reproduce the format-only diagnostic from the archived single-file SWE predictions."""

import argparse
import hashlib
import json
import re
import sys
from itertools import pairwise
from pathlib import Path

HUNK = re.compile(r"@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@(.*)")


def normalize(patch):
    lines = patch.splitlines(keepends=True)
    headers = [i for i in range(len(lines) - 1) if lines[i].startswith("--- ") and lines[i + 1].startswith("+++ ")]
    if len(headers) != 1:
        raise ValueError("This replay requires one unambiguous file-header pair per archived patch")
    old_header = headers[0]
    for index, prefix in ((old_header, "a/"), (old_header + 1, "b/")):
        path = lines[index][4:].split("\t", 1)[0].rstrip("\r\n")
        if path != "/dev/null" and not path.startswith(prefix):
            lines[index] = lines[index][:4] + prefix + lines[index][4:]

    starts = [i for i in range(old_header + 2, len(lines)) if lines[i].startswith("@@ ")]
    for i, end in pairwise([*starts, len(lines)]):
        header = HUNK.fullmatch(lines[i].rstrip("\r\n"))
        if header is None:
            raise ValueError(f"Unexpected hunk header {lines[i]!r}")
        body = lines[i + 1 : end]
        if any(line[0] not in " +-\n" and not line.startswith("\\ No newline at end of file") for line in body):
            raise ValueError("Unexpected hunk body line in archived prediction")
        old = sum(line[0] in " -\n" for line in body)
        new = sum(line[0] in " +\n" for line in body)
        newline = lines[i][len(header[0]) :]
        lines[i] = f"@@ -{header[1]},{old} +{header[2]},{new} @@{header[3]}{newline}"
    return "".join(lines)


def rejected_predictions(run):
    protocol = json.loads((run / "grading-protocol.json").read_text())
    predictions = (run / "predictions.jsonl").read_bytes()
    if hashlib.sha256(predictions).hexdigest() != protocol["predictions_sha256"]:
        raise ValueError("Predictions checksum differs from the archived grading protocol")
    run_id = protocol["run_id"]
    report = json.loads((run / f"gemma.{run_id}.json").read_text())
    rows = {row["instance_id"]: row for row in map(json.loads, predictions.splitlines())}
    results = []
    for issue in sorted(report["error_ids"]):
        row = rows[issue]
        log = run / "logs/run_evaluation" / run_id / row["model_name_or_path"] / issue / "run_instance.log"
        if ">>>>> Patch Apply Failed:" not in log.read_text():
            raise ValueError(f"{issue} has an unconfirmed patch rejection")
        results.append(
            {
                "instance_id": issue,
                "model_name_or_path": "gemma-format-diagnostic",
                "model_patch": normalize(row["model_patch"]),
            }
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Directory containing the native baseline report and predictions")
    for prediction in rejected_predictions(parser.parse_args().run):
        sys.stdout.write(json.dumps(prediction) + "\n")
