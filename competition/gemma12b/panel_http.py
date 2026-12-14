"""Generate the fixed one-sample Gemma panel on a local vLLM endpoint."""

# ruff: noqa: T201
import argparse
import base64
import fcntl
import hashlib
import json
import mimetypes
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlparse

import requests
from evaluate import BUDGET, correct, mmlu_pro_answer, save, selected, weights_digest
from fetch import SOURCES, directory
from panel import OUT, SEED, digest, lines, read_lines

EVALUATOR_FILES = ("panel_http.py", "evaluate.py", "answer_scoring.py")


def evaluator_digest():
    folder = Path(__file__).resolve().parent
    return digest("".join((folder / name).read_text() for name in EVALUATOR_FILES))


def post_item(url, model, row, budget):
    content = []
    if image_name := row.get("image"):
        path = OUT / image_name
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["group"]:
            raise ValueError(f"Screenshot changed for {row['id']}")
        mime = mimetypes.guess_type(path.name)[0]
        if mime not in ("image/jpeg", "image/png", "image/webp"):
            raise ValueError(f"Unknown screenshot format: {path.name}")
        encoded = base64.b64encode(raw).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}})
    content.append({"type": "text", "text": row["prompt"]})
    item_seed = int(digest(f"{SEED}:{row['id']}")[:16], 16) & ((1 << 63) - 1)
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": budget,
        "n": 1,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 64,
        "seed": item_seed,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    with requests.Session() as session:
        session.trust_env = False
        response = session.post(url + "/chat/completions", json=payload, timeout=(10, 10800), allow_redirects=False)
    if not response.ok:
        raise RuntimeError(f"{row['id']}: HTTP {response.status_code}: {response.text[:1000]}")
    body = response.json()
    choice = body["choices"][0]
    answer = choice["message"].get("content") or ""
    stop = choice["finish_reason"]
    if stop not in ("stop", "length"):
        raise ValueError(f"Unexpected stop reason for {row['id']}: {stop}")
    usage = body["usage"]
    return {
        "id": row["id"],
        "seed": item_seed,
        "answer": answer,
        "reasoning": choice["message"].get("reasoning") or choice["message"].get("reasoning_content"),
        "finish_reason": stop,
        "usage": {
            "prompt_tokens": usage["prompt_tokens"],
            "generated_tokens": usage["completion_tokens"],
            "hit_output_limit": stop == "length",
        },
    }


def run(args):
    endpoint = args.base_url.rstrip("/")
    parsed = urlparse(endpoint)
    if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"} or parsed.path != "/v1":
        raise ValueError("Use a local loopback /v1 URL.")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.name) or args.workers < 1:
        raise ValueError("Use a simple run name and a positive worker count.")
    with requests.Session() as session:
        session.trust_env = False
        metadata = session.get(endpoint + "/models", timeout=10)
        metadata.raise_for_status()
        card = next((c for c in metadata.json()["data"] if c["id"] == args.model), None)
        if card is None:
            raise ValueError(f"The endpoint does not serve {args.model}")
        version = session.get(endpoint.removesuffix("/v1") + "/version", timeout=10)
        version.raise_for_status()
        server_version = version.json()["version"]
    path = args.checkpoint.resolve(strict=True)
    advertised_path = Path(card["root"]).resolve() if card.get("root") else None
    if advertised_path != path:
        raise ValueError(f"Served model root {advertised_path} differs from requested checkpoint {path}")
    rows = selected(args.panel)
    if args.source:
        if args.agent_suite:
            raise ValueError("Use a full panel for comparisons with the agent suite.")
        rows = [row for row in rows if row["source"] == args.source]
        if not rows:
            raise ValueError(f"No {args.source} questions in {args.panel}.")
    refs_path = OUT / "references.jsonl"
    refs = {r["id"]: r["answer"] for r in read_lines(refs_path)}
    protocol = {
        "panel": args.panel,
        "agent_suite": args.agent_suite,
        "include_nll": False,
        "questions": digest(lines(rows)),
        "references": hashlib.sha256(refs_path.read_bytes()).hexdigest(),
        "base_revision": SOURCES["model"]["revision"],
        "backend": "vllm",
        "vllm_version": server_version,
        "seed": SEED,
        "thinking": True,
        "sampling": True,
        "mmlu_pro_extraction": True,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 64,
        "seed_policy": "first 64 bits of sha256(base_seed:item_id), masked to positive signed int64",
        "budgets": dict.fromkeys(BUDGET, 8) if args.panel == "smoke" else BUDGET,
        "context_limit": card["max_model_len"],
        "context_policy": "full processed prompt plus the source generation budget, no truncation",
        "evaluator": evaluator_digest(),
    }
    if args.source:
        protocol["source"] = args.source
    out = OUT / "runs" / f"{args.name}-{args.panel}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        model_hash = weights_digest(path)
        if out.exists():
            result = json.loads(out.read_text())
            if result["protocol"] != protocol or result["weights_sha256"] != model_hash:
                raise ValueError(f"Run protocol or model changed: {out}")
        else:
            result = {
                "model": str(path),
                "weights_sha256": model_hash,
                "protocol": protocol,
                "predictions": {},
                "token_usage": {},
            }
            save(out, result)
        raw_dir = out.with_suffix(".responses")
        raw_dir.mkdir(exist_ok=True)
        by_id = {r["id"]: r for r in rows}
        todo = []
        for row in rows:
            key = row["id"]
            archived = raw_dir / f"{key}.json"
            if key in result["predictions"]:
                continue
            if not archived.exists():
                todo.append(row)
                continue
            response = json.loads(archived.read_text())
            if response["id"] != key:
                raise ValueError(f"Response ID mismatch in {archived}")
            result["predictions"][key] = response["answer"]
            result["token_usage"][key] = response["usage"]
        save(out, result)
        print(f"Resuming {out.name}: {len(todo)} requests remaining", flush=True)
        failures = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(post_item, endpoint, args.model, row, protocol["budgets"][row["source"]]): row["id"]
                for row in todo
            }
            for future in as_completed(futures):
                key = futures[future]
                try:
                    response = future.result()
                except (ValueError, RuntimeError, requests.RequestException) as e:
                    failures.append(key)
                    print(f"{key} failed: {e}", flush=True)
                    continue
                save(raw_dir / f"{key}.json", response)
                result["predictions"][key] = response["answer"]
                result["token_usage"][key] = response["usage"]
                save(out, result)
                print(f"{len(result['predictions'])}/{len(rows)} {key}", flush=True)
        if failures:
            raise RuntimeError(f"Failed requests remain eligible for resume: {failures}")
        totals = {source: Counter(n=0, correct=0, output_limit=0) for source in {r["source"] for r in rows}}
        for key, answer in result["predictions"].items():
            source = by_id[key]["source"]
            hit_output_limit = result["token_usage"][key]["hit_output_limit"]
            totals[source].update(
                n=1,
                correct=int(
                    correct(
                        source,
                        answer,
                        refs[key],
                        mmlu_pro_extraction=True,
                        finish_reason="length" if hit_output_limit else "stop",
                    )
                ),
                output_limit=int(hit_output_limit),
            )
            if source == "mmlu":
                totals[source].update(unparsed=int(mmlu_pro_answer(answer) is None))
        summary = {"run": out.name, "weights_sha256": model_hash, "generation_accuracy": totals}
        save(out.with_suffix(".summary.json"), summary)
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True, help="served vLLM alias")
    parser.add_argument("--checkpoint", type=Path, default=directory("model"))
    parser.add_argument("--name", required=True)
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--source", choices=tuple(BUDGET), help="only generate this benchmark")
    parser.add_argument("--panel", choices=("extended", "quick", "smoke"), default="extended")
    parser.add_argument(
        "--agent-suite", action="store_true", help="include the separately run agent suite in comparisons"
    )
    run(parser.parse_args())
