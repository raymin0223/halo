"""Replace one fully rerun benchmark in a checkpoint's single-sample panel."""

# ruff: noqa: T201
import argparse
import ast
import fcntl
import hashlib
import json
import os
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

from evaluate import BUDGET, correct, mmlu_pro_answer, save, selected
from fetch import ROOT
from panel import OUT, SEED, digest, lines, read_lines
from panel_http import EVALUATOR_FILES, evaluator_digest

HERE = Path(__file__).resolve().parent


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def functions(source, names):
    return {
        item.name: ast.dump(item)
        for item in ast.parse(source).body
        if isinstance(item, ast.FunctionDef) and item.name in names
    }


def verify_code(original, replacement, old_ref):
    """Verify the original request code before rescoring both components together."""
    if re.fullmatch(r"[0-9a-f]{7,40}", old_ref) is None:
        raise ValueError("Supply the original run's hexadecimal Git commit.")
    scorer_path = (HERE / "answer_scoring.py").relative_to(ROOT)
    has_shared_scorer = subprocess.check_output(
        ["git", "-C", str(ROOT), "ls-tree", "--name-only", old_ref, "--", str(scorer_path)],
        text=True,
    ).strip()
    previous = []
    for name in EVALUATOR_FILES:
        path = HERE / name
        if name == "answer_scoring.py" and not has_shared_scorer:
            continue
        old = subprocess.check_output(
            ["git", "-C", str(ROOT), "show", f"{old_ref}:{path.relative_to(ROOT)}"], text=True
        )
        if name == "panel_http.py":
            old_post = functions(old, {"post_item"})
            if not old_post or old_post != functions(path.read_text(), {"post_item"}):
                raise ValueError("Request generation differs between runs.")
        previous.append(old)
    if digest("".join(previous)) != original["evaluator"] or evaluator_digest() != replacement["evaluator"]:
        raise ValueError("Evaluator hashes do not match the supplied original and current code.")


def verify_component(path, run, rows):
    protocol = run["protocol"]
    ids = {r["id"] for r in rows}
    if protocol["questions"] != digest(lines(rows)):
        raise ValueError(f"Changed prompts or selection for {path}")
    if set(run["predictions"]) != ids or set(run["token_usage"]) != ids:
        raise ValueError(f"Incomplete component {path}")


def combine(original_path, replacement_path, output, original_code_ref):
    if output.resolve() in {original_path.resolve(), replacement_path.resolve()}:
        raise ValueError("Choose a new output file for the combined panel.")
    original, replacement = (json.loads(p.read_text()) for p in (original_path, replacement_path))
    a, b = original["protocol"], replacement["protocol"]
    source = b["source"]
    if a.get("source") or source not in BUDGET or b.get("agent_suite") or a["panel"] != "extended":
        raise ValueError("Expected a full extended panel and a single-source rerun.")
    if original["weights_sha256"] != replacement["weights_sha256"] or original["model"] != replacement["model"]:
        raise ValueError("Checkpoint mismatch between components.")
    variable = {"source", "questions", "budgets", "evaluator", "agent_suite"}
    if {k: v for k, v in a.items() if k not in variable} != {k: v for k, v in b.items() if k not in variable}:
        raise ValueError("Sampling, sources, or serving protocol differ between components.")
    if a["references"] != file_hash(OUT / "references.jsonl") or b["budgets"] != BUDGET:
        raise ValueError("Reference file or new output limits differ from the current protocol.")
    if any(a["budgets"][s] != b["budgets"][s] for s in BUDGET if s != source):
        raise ValueError("A benchmark selected for reuse has a changed output budget.")
    verify_code(a, b, original_code_ref)
    rows = selected("extended")
    verify_component(original_path, original, rows)
    verify_component(replacement_path, replacement, [r for r in rows if r["source"] == source])
    refs = {r["id"]: r["answer"] for r in read_lines(OUT / "references.jsonl")}
    protocol = {k: v for k, v in b.items() if k != "source"}
    protocol.update(questions=digest(lines(rows)), agent_suite=a["agent_suite"])
    result = {
        "model": replacement["model"],
        "weights_sha256": replacement["weights_sha256"],
        "protocol": protocol,
        "predictions": {},
        "token_usage": {},
        "components": {
            "original": {
                "file": original_path.name,
                "sha256": file_hash(original_path),
                "code_ref": original_code_ref,
            },
            "replacement": {"file": replacement_path.name, "sha256": file_hash(replacement_path), "source": source},
        },
    }
    totals = defaultdict(lambda: Counter(n=0, correct=0, output_limit=0))
    entries = []
    for row in rows:
        key, dataset = row["id"], row["source"]
        path, report = (replacement_path, replacement) if dataset == source else (original_path, original)
        raw_path = path.with_suffix(".responses") / f"{key}.json"
        raw = json.loads(raw_path.read_text())
        seed = int(digest(f"{SEED}:{key}")[:16], 16) & ((1 << 63) - 1)
        usage = raw["usage"]
        if (
            raw["id"] != key
            or raw["seed"] != seed
            or raw["answer"] != report["predictions"][key]
            or usage != report["token_usage"][key]
            or not 0 <= usage["generated_tokens"] <= BUDGET[dataset]
            or usage["hit_output_limit"] != (raw["finish_reason"] == "length")
        ):
            raise ValueError(f"Archived response differs from its run protocol: {raw_path}")
        result["predictions"][key] = raw["answer"]
        result["token_usage"][key] = usage
        totals[dataset].update(
            n=1,
            correct=int(correct(dataset, raw["answer"], refs[key], True, finish_reason=raw["finish_reason"])),
            output_limit=int(usage["hit_output_limit"]),
        )
        if dataset == "mmlu":
            totals[dataset].update(unparsed=int(mmlu_pro_answer(raw["answer"]) is None))
        entries.append(raw_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if output.exists() and json.loads(output.read_text()) != result:
            raise ValueError(f"Existing panel has different provenance or predictions: {output}")
        dest_dir = output.with_suffix(".responses")
        dest_dir.mkdir(exist_ok=True)
        for raw_path in entries:
            dest = dest_dir / raw_path.name
            if dest.exists():
                if file_hash(dest) != file_hash(raw_path):
                    raise ValueError(f"Existing response differs: {dest}")
            else:
                os.link(raw_path, dest)
        summary = {"run": output.name, "weights_sha256": result["weights_sha256"], "generation_accuracy": totals}
        save(output, result)
        save(output.with_suffix(".summary.json"), summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--original-code-ref", required=True)
    parser.add_argument("--replacement", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    combine(args.original, args.replacement, args.output, args.original_code_ref)
