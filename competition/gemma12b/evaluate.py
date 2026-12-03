"""Generate paired local predictions and compare exact-answer and grounding accuracy."""

# ruff: noqa: T201, PLC0415
# CLI output; GPU-only imports are deferred for offline scoring.

import argparse
import fcntl
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from fetch import SOURCES, directory
from panel import OUT, SEED, digest, lines, read_lines

BUDGET = {"aime": 32_768, "mmlu": 32_768, "screenspot": 4_096}
AGENT_TASK_COUNTS = {"swe": 48, "support": 48, "research": 64, "app": 48}
AGENT_PRIMARY_METRICS = {"swe": "resolved_rate", "support": "macro_success_at_1", "research": "accuracy", "app": "tgc"}


def final_text(decoded):
    if "<|channel>thought" in decoded and "<channel|>" not in decoded:
        return ""
    return re.split(r"<turn\|>|<eos>", decoded.rsplit("<channel|>", 1)[-1], maxsplit=1)[0].strip()


def mmlu_pro_answer(output):
    final = final_text(output)
    for pattern in (r"(?i:\banswer is)\s*\(?([A-J])\b", r"(?i:\banswer:)\s*\(?([A-J])\b"):
        match = re.search(pattern, final)
        if match:
            return match.group(1)
    letters = re.findall(r"\b[A-J]\b", final)
    return letters[-1] if letters else None


def correct(source, output, reference, mmlu_pro_extraction=False):
    if source == "mmlu" and mmlu_pro_extraction:
        return mmlu_pro_answer(output) == reference
    final = final_text(output).splitlines()
    if not final:
        return False
    answer = re.sub(r"^Answer:\s*", "", final[-1].strip(), flags=re.I).strip()
    if source == "aime":
        return bool(re.fullmatch(r"[0-9]{1,3}", answer) and int(answer) == reference)
    if source == "mmlu":
        return bool(re.fullmatch(r"[A-J]", answer.upper()) and answer.upper() == reference)
    match = re.fullmatch(r"\(\s*(\d{1,4})\s*,\s*(\d{1,4})\s*\)", answer)
    if not match:
        return False
    x, y = map(int, match.groups())
    left, top, right, bottom = reference
    return left <= x <= right and top <= y <= bottom


def make_input(row, processor):
    from PIL import Image

    parts, images = [], []
    if name := row.get("image"):
        path = OUT / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["group"]:
            raise ValueError(f"Image drift for {row['id']}")
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
        parts.append({"type": "image"})
    parts.append({"type": "text", "text": row["prompt"]})
    text = processor.apply_chat_template(
        [{"role": "user", "content": parts}], tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    return processor(text=text, images=images or None, add_special_tokens=False, truncation=False, return_tensors="pt")


def selected(panel):
    rows = [r for r in read_lines(OUT / "panel.jsonl") if panel == "extended" or r["quick"]]
    if panel == "smoke":
        return [next(r for r in rows if r["source"] == source) for source in ("mmlu", "screenspot")]
    return rows


def weights_digest(path):
    files = sorted(path.glob("*.safetensors"))
    if not files:
        raise ValueError(f"No safetensors checkpoint in {path}")
    hashes = []
    for file in files:
        with file.open("rb") as handle:
            hashes.append([file.name, hashlib.file_digest(handle, "sha256").hexdigest()])
    return digest(json.dumps(hashes))


def save(path, result):
    with TemporaryDirectory(dir=path.parent) as staging:
        temporary = Path(staging) / "result.json"
        temporary.write_text(json.dumps(result, ensure_ascii=False))
        temporary.replace(path)


def run(args):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.name):
        raise ValueError("Use a simple run name")
    if args.agent_suite and args.panel != "extended":
        raise ValueError("The four-domain agent suite requires the extended panel.")
    out = OUT / "runs" / f"{args.name}-{args.panel}.json"
    out.parent.mkdir(exist_ok=True)
    with out.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run_locked(args, out)


def run_locked(args, out):
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if not torch.cuda.is_available():
        raise SystemExit("This evaluation requires a CUDA GPU.")
    path = args.model.resolve(strict=True)
    rows = selected(args.panel)
    processor = AutoProcessor.from_pretrained(directory("model"), local_files_only=True)
    # Use the pinned base model's sampling parameters and stop tokens for both checkpoints.
    config = transformers.GenerationConfig.from_pretrained(directory("model"), local_files_only=True)
    text_config = transformers.AutoConfig.from_pretrained(path, local_files_only=True).get_text_config()
    protocol = {
        "panel": args.panel,
        "agent_suite": args.agent_suite,
        "include_nll": args.include_nll or args.panel == "smoke",
        "questions": digest(lines(rows)),
        "base_revision": SOURCES["model"]["revision"],
        "transformers": transformers.__version__,
        "torch": str(torch.__version__),
        "seed": SEED,
        "thinking": True,
        "sampling": config.do_sample,
        "mmlu_pro_extraction": True,
        "temperature": config.temperature,
        "top_p": config.top_p,
        "top_k": config.top_k,
        "seed_policy": "sha256(base_seed:item_id), first 64 bits",
        "budgets": dict.fromkeys(BUDGET, 8) if args.panel == "smoke" else BUDGET,
        "context_limit": text_config.max_position_embeddings,
        "context_policy": "full processed prompt plus the source generation budget, no truncation",
        "attention": "sdpa",
        "dtype": "bfloat16",
        "gpu": torch.cuda.get_device_name(0),
        "evaluator": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    protocol["references"] = hashlib.sha256((OUT / "references.jsonl").read_bytes()).hexdigest()
    if protocol["include_nll"]:
        protocol["demonstrations"] = hashlib.sha256((OUT / "sft-provenance.jsonl").read_bytes()).hexdigest()
    model_hash = weights_digest(path)
    if out.exists():
        result = json.loads(out.read_text())
        if result["protocol"] != protocol or result["weights_sha256"] != model_hash:
            raise ValueError(f"Settings or weights changed since {out} was created; use a new name.")
    else:
        result = {
            "model": str(path),
            "weights_sha256": model_hash,
            "protocol": protocol,
            "predictions": {},
            "token_usage": {},
        }
        if protocol["include_nll"]:
            result["held_out_loss"] = {}
    torch.manual_seed(SEED)
    model = AutoModelForImageTextToText.from_pretrained(
        path, local_files_only=True, dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="sdpa"
    ).eval()
    with torch.inference_mode():
        for row in rows:
            if row["id"] in result["predictions"]:
                continue
            inputs = make_input(row, processor).to(model.device, dtype=torch.bfloat16)
            prompt_tokens = inputs["input_ids"].shape[-1]
            budget = protocol["budgets"][row["source"]]
            if prompt_tokens + budget > protocol["context_limit"]:
                raise ValueError(
                    f"{row['id']} needs {prompt_tokens} input + {budget} output tokens, "
                    f"exceeding the checkpoint context limit of {protocol['context_limit']}."
                )
            # The same item gets the same random stream after a restart or a different preceding answer.
            torch.manual_seed(int(digest(f"{SEED}:{row['id']}")[:16], 16))
            tokens = model.generate(**inputs, generation_config=config, max_new_tokens=budget)
            answer = tokens[0, prompt_tokens:]
            result["predictions"][row["id"]] = processor.tokenizer.decode(answer, skip_special_tokens=False)
            result["token_usage"][row["id"]] = {
                "prompt_tokens": prompt_tokens,
                "generated_tokens": answer.numel(),
                "hit_output_limit": answer.numel() == budget and answer[-1].item() not in config.eos_token_id,
            }
            save(out, result)
            print(f"{len(result['predictions'])}/{len(rows)} {row['id']}", flush=True)
        if not protocol["include_nll"]:
            return out
        from check_data import batches

        for meta, batch in batches(processor, "test"):
            if meta["group"] in result["held_out_loss"]:
                continue
            batch = {
                key: value.to(device=model.device, dtype=torch.bfloat16 if value.is_floating_point() else value.dtype)
                for key, value in batch.items()
            }
            n = int((batch["labels"][:, 1:] != -100).sum())
            loss = model(**batch, use_cache=False).loss.item()
            if n <= 0 or not math.isfinite(loss):
                raise ValueError(f"Invalid held-out loss for {meta['group']}")
            result["held_out_loss"][meta["group"]] = [meta["stratum"], n, loss]
            save(out, result)
    return out


def compare(before, after):
    a, b = (json.loads(p.read_text()) for p in (before, after))
    if a["protocol"] != b["protocol"]:
        raise ValueError("Incompatible protocols")
    rows = selected(a["protocol"]["panel"])
    if source := a["protocol"].get("source"):
        rows = [r for r in rows if r["source"] == source]
    if digest(lines(rows)) != a["protocol"]["questions"]:
        archived = OUT / "panels" / f"{a['protocol']['questions']}.jsonl"
        if not archived.exists() or digest(archived.read_text()) != a["protocol"]["questions"]:
            raise ValueError("Evaluation panel changed and its original inputs are unavailable")
        rows = read_lines(archived)
    if hashlib.sha256((OUT / "references.jsonl").read_bytes()).hexdigest() != a["protocol"]["references"]:
        raise ValueError("Reference answers changed")
    refs = {r["id"]: r["answer"] for r in read_lines(OUT / "references.jsonl")}
    ids = {r["id"] for r in rows}
    if ids != set(a["predictions"]) or ids != set(b["predictions"]):
        raise ValueError("Incomplete or mismatched runs")
    totals = {}
    for r in rows:
        key, source = r["id"], r["source"]
        x, y = [
            correct(source, run["predictions"][key], refs[key], a["protocol"].get("mmlu_pro_extraction", False))
            for run in (a, b)
        ]
        tally = totals.setdefault(source, Counter(n=0, before=0, after=0, gained=0, lost=0))
        tally.update(n=1, before=int(x), after=int(y), gained=int(y and not x), lost=int(x and not y))
        if "token_usage" in a and "token_usage" in b:
            tally.update(
                before_hit_output_limit=int(a["token_usage"][key]["hit_output_limit"]),
                after_hit_output_limit=int(b["token_usage"][key]["hit_output_limit"]),
            )
    for tally in totals.values():
        tally["change_percentage_points"] = round(100 * (tally["after"] - tally["before"]) / tally["n"], 2)
    summary = {
        "runs": {
            label: {"file": path.name, "weights_sha256": run["weights_sha256"]}
            for label, path, run in (("before", before, a), ("after", after, b))
        },
        "protocol": a["protocol"],
        "generation_accuracy": totals,
    }
    if a["protocol"].get("agent_suite"):
        summary["agent_tasks"] = compare_agents(before, after, a["weights_sha256"], b["weights_sha256"])
    # Historical reports collected the held-out diagnostic unconditionally.
    if a["protocol"].get("include_nll", "demonstrations" in a["protocol"]):
        summary["held_out_assistant_nll"] = compare_nll(a, b)
    return summary


def compare_nll(a, b):
    if hashlib.sha256((OUT / "sft-provenance.jsonl").read_bytes()).hexdigest() != a["protocol"]["demonstrations"]:
        raise ValueError("Held-out demonstrations changed")
    expected = {r["group"] for r in read_lines(OUT / "sft-provenance.jsonl") if r["split"] == "test"}
    if expected != set(a["held_out_loss"]) or expected != set(b["held_out_loss"]):
        raise ValueError("Incomplete held-out loss evaluation")
    domains = {
        "swe_smith": "SWE",
        "swe_gym": "SWE",
        "airline": "Support",
        "retail": "Support",
        "telecom": "Support",
        "seeker": "Research",
        "toolace": "App",
        "android": "App",
    }
    accum = defaultdict(Counter)
    for group in expected:
        source, n, x = a["held_out_loss"][group]
        other, m, y = b["held_out_loss"][group]
        if (source, n) != (other, m):
            raise ValueError("Held-out target spans differ")
        accum[domains[source]].update(tokens=n, before_sum=n * x, after_sum=n * y)
    return {
        d: {"tokens": t["tokens"], "before": t["before_sum"] / t["tokens"], "after": t["after_sum"] / t["tokens"]}
        for d, t in sorted(accum.items())
    }


def compare_agents(before, after, before_weights, after_weights):
    reports = []
    for path, expected_weights in ((before, before_weights), (after, after_weights)):
        sidecar = path.with_suffix(".agents") / "summary.json"
        run = json.loads(sidecar.read_text())
        if run.get("checkpoint_sha256") != expected_weights:
            raise ValueError(f"Agent run checkpoint differs from {path.name}")
        if set(run["domains"]) != set(AGENT_TASK_COUNTS) or not run.get("protocol"):
            raise ValueError(f"Incomplete four-domain agent report: {sidecar}")
        reports.append(run)
    a, b = reports
    if a["protocol"] != b["protocol"]:
        raise ValueError("Incompatible agent evaluation protocols")
    domains = {}
    for name, size in AGENT_TASK_COUNTS.items():
        x, y = a["domains"][name], b["domains"][name]
        xs, ys = x["scores"], y["scores"]
        if len(xs) != size or xs.keys() != ys.keys():
            raise ValueError(f"Incomplete or mismatched agent tasks for {name}")
        if any(v not in (0, 1) for scores in (xs, ys) for v in scores.values()):
            raise ValueError(f"Invalid task outcome for {name}")
        xm, ym = x["metrics"], y["metrics"]
        if xm.keys() != ym.keys() or AGENT_PRIMARY_METRICS[name] not in xm:
            raise ValueError(f"Missing or mismatched native metrics for {name}")
        metrics = {}
        for key, start in xm.items():
            end = ym[key]
            if any(not isinstance(v, (int, float)) or not 0 <= v <= 1 for v in (start, end)):
                raise ValueError(f"Invalid fractional agent metric {name}/{key}")
            metrics[key] = {
                "before": start,
                "after": end,
                "delta": end - start,
                "change_percentage_points": round(100 * (end - start), 4),
            }
        domains[name] = {
            "n": size,
            "before": sum(xs.values()),
            "after": sum(ys.values()),
            "gained": sum(ys[k] > v for k, v in xs.items()),
            "lost": sum(ys[k] < v for k, v in xs.items()),
            "metrics": metrics,
        }
    return {"protocol": a["protocol"], "domains": domains}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    gen = subs.add_parser("run")
    gen.add_argument("--model", type=Path, default=directory("model"))
    gen.add_argument("--name", required=True)
    gen.add_argument("--panel", choices=("extended", "quick", "smoke"), default="extended", help="default: extended")
    gen.add_argument("--include-nll", action="store_true", help="also score the 16 held-out assistant responses")
    gen.add_argument("--agent-suite", action="store_true", help=argparse.SUPPRESS)
    report = subs.add_parser("compare")
    report.add_argument("before", type=Path)
    report.add_argument("after", type=Path)
    report.add_argument("--output", type=Path, help="save the paired report as JSON")
    args = parser.parse_args()
    if args.action == "run":
        print(run(args))
    else:
        summary = compare(args.before, args.after)
        if args.output:
            if args.output.resolve() in (args.before.resolve(), args.after.resolve()):
                parser.error("Choose a report path distinct from the input runs.")
            save(args.output, summary)
        print(json.dumps(summary, indent=2))
