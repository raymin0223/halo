"""Measure pass@1 on frozen development benchmarks at each recurrent depth."""

# ruff: noqa: PLC0415, T201
# Each benchmark has a separate pinned interpreter. Only load its harness in that worker.
import argparse
import asyncio
import fcntl
import hashlib
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __package__:
    from . import dev_dataset
    from .agents.app_react import APPWORLD_PROMPTS, DEFAULT_APPWORLD_MODE
    from .agents.research import DEFAULT_SECTION_MODE, DEFAULT_TOOL_BUDGET, SECTION_MODES
    from .looped.inkling_layout import e4b_loop_layout
    from .mixed_rl import support_prompt
    from .native_e4b import STOCK_E4B_ARCHITECTURE, is_stock_e4b
else:
    import dev_dataset
    from agents.app_react import APPWORLD_PROMPTS, DEFAULT_APPWORLD_MODE
    from agents.research import DEFAULT_SECTION_MODE, DEFAULT_TOOL_BUDGET, SECTION_MODES
    from looped.inkling_layout import e4b_loop_layout
    from mixed_rl import support_prompt
    from native_e4b import STOCK_E4B_ARCHITECTURE, is_stock_e4b

HERE = Path(__file__).resolve().parent
PHASE = HERE.parents[1] / "private_record/phase1"
PILOT = ["df61dc5_3", "396c5a2_1", "3ab5b8b_3", "383cbac_2"]
COMPARE_SHA = "477961ec4999bd9f2a78907cefd352131097e395399e1debd22cfba811d7a727"
DOMAINS = ("support", "research", "app")
KNOWLEDGE_COUNTS = {
    "quick": {"aime": 4, "mmlu": 14},
    "extended": {"aime": 30, "mmlu": 112},
    "half": {"aime": 15, "mmlu": 56},
    dev_dataset.NAME: {key: dev_dataset.COUNTS[key] for key in ("aime", "mmlu")},
}
AGENT_WORKERS = {"support": 24, "research": 16, "app": 16}
DEV_V2_CONCURRENCY = 32
SEED = 42
METRIC = "pass@1"
SAMPLING = {"thinking": True, "temperature": 1.0, "top_p": 0.95, "top_k": 64, "max_new_tokens": 32768}


def read(path):
    return json.loads(path.read_bytes())


def half_sample(rows):
    ranked = sorted(rows, key=lambda row: hashlib.sha256(f"{SEED}:{row['id']}".encode()).digest())
    return ranked[: len(rows) // 2]


def panel(*, size=None):
    if size in dev_dataset.PANEL_NAMES:
        dataset, _ = dev_dataset.load(panel=size)
        return {key: dataset["rows"][key] for key in DOMAINS}
    path = PHASE / "agent-panels/compare.json"
    if hashlib.sha256(path.read_bytes()).hexdigest() != COMPARE_SHA:
        raise ValueError("Development panel fingerprint changed")
    full = read(path)
    if size == "full":
        return {key: full[key] for key in DOMAINS}
    if size == "half":
        return {key: half_sample(full[key]) for key in DOMAINS}
    selected = {}
    for key, column, strata in [
        ("support", "domain", ("airline", "retail", "telecom")),
        ("research", "question_type", ("single-target", "multi-target")),
    ]:
        selected[key] = []
        for name in strata:
            bucket = [row for row in full[key] if row[column] == name]
            selected[key].extend(bucket[:2])
    by_id = {r["id"]: r for r in full["app"]}
    selected["app"] = [by_id[key] for key in PILOT]
    return selected


def worker(args):
    key = args.worker
    rows = panel(size=args.candidate_panel)[key]
    args.output.mkdir(parents=True, exist_ok=True)
    uses_pinned_panel = args.candidate_panel in dev_dataset.PANEL_NAMES
    worker_limit = DEV_V2_CONCURRENCY if key == "research" and uses_pinned_panel else AGENT_WORKERS[key]
    args.workers = min(len(rows), worker_limit)
    if key == "support":
        import support

        support.run(
            args,
            panel=rows,
            seed=args.seed,
            customer_max_tokens=(
                dev_dataset.SUPPORT_CUSTOMER_MAX_OUTPUT_TOKENS if uses_pinned_panel else support.MAX_TOKENS
            ),
            support_role_guidance=(
                getattr(args, "support_prompt_version", support_prompt.SUPPORT_ROLE_GUIDANCE_VERSION)
                if uses_pinned_panel else False
            ),
        )
    elif key == "research":
        import research

        asyncio.run(
            research.run(
                args.output,
                args.model,
                args.base_url,
                args.workers,
                panel=rows,
                seed=args.seed,
                tool_budget=args.research_tool_budget,
                section_mode=args.research_section_mode,
            )
        )
    else:
        import run_app_react

        args.weights = os.environ["HALO_EVAL_CHECKPOINT_SHA256"]
        if args.candidate_panel is not None:
            split = "test" if uses_pinned_panel else "compare"
            if uses_pinned_panel:
                args.max_episode_output_tokens = dev_dataset.APPWORLD_MAX_EPISODE_OUTPUT_TOKENS
            run_app_react.run(args, seed=args.seed, task_ids=[row["id"] for row in rows], split=split)
        else:
            if run_app_react.pilot_ids(read(PHASE / "agent-panels/compare.json")["app"]) != PILOT:
                raise ValueError("AppWorld pilot changed")
            args.stage = "pilot"
            run_app_react.run(args, seed=args.seed)


def model_layout(checkpoint):
    config = read(checkpoint / "config.json")
    architectures = config.get("architectures")
    e4b = ["LoopedGemma4E4BForConditionalGeneration"]
    variant = config.get("loop_variant", "inkling")
    if is_stock_e4b(config):
        layout = "stock"
        recurrent, max_passes = 0, 1
    elif variant == "inkling" and architectures in (["LoopedGemmaForConditionalGeneration"], e4b):
        layout = config.get("loop_reader_layout", "shared")
        recurrent, max_passes = 24, 3
    elif variant == "dory" and architectures == e4b and config.get("loop_boundary") == "anchor_gated":
        layout = f"dory:{config['loop_boundary']}"
    else:
        raise ValueError(f"Expected a converted Inkling or Dory E4B checkpoint at {checkpoint}")
    text = config["text_config"]
    layers = text["num_hidden_layers"]
    shared = text.get("num_kv_shared_layers", 0)
    if architectures == e4b:
        loop = e4b_loop_layout(
            config.get("inkling_arch_version", "1.0"), variant,
            pass_specific_ple=config.get("inkling_pass_specific_ple", False),
        )
        recurrent, max_passes = loop.core_layers, loop.max_passes
    return architectures[0], layout, text["max_position_embeddings"], layers, shared, recurrent, max_passes


def knowledge_panel(archived_protocol, size):
    from evaluate import BUDGET, selected
    from panel import OUT, digest, lines, read_lines
    from panel import SEED as PANEL_SEED

    extended = selected("extended")
    references_path = OUT / "references.jsonl"
    questions_hash = digest(lines(extended))
    references_hash = hashlib.sha256(references_path.read_bytes()).hexdigest()
    if (questions_hash, references_hash) != (archived_protocol["questions"], archived_protocol["references"]):
        raise ValueError("Standalone questions or references differ from the selected development evaluation")
    settings = {key: archived_protocol[key] for key in ("thinking", "temperature", "top_p", "top_k")}
    counts = KNOWLEDGE_COUNTS[size]
    for key in counts:
        if BUDGET[key] != archived_protocol["budgets"][key] or dict(settings, max_new_tokens=BUDGET[key]) != SAMPLING:
            raise ValueError(f"{key} sampling differs from the selected development evaluation")
    if not archived_protocol["seed"] == PANEL_SEED == SEED or archived_protocol["mmlu_pro_extraction"] is not True:
        raise ValueError("Standalone seed or MMLU-Pro extraction differs from the selected evaluation")
    rows = {key: [row for row in extended if row["source"] == key] for key in counts}
    if size == "half":
        rows = {key: half_sample(items) for key, items in rows.items()}
    elif size == "quick":
        rows = {key: [row for row in items if row["quick"]] for key, items in rows.items()}
    refs = {row["id"]: row["answer"] for row in read_lines(references_path)}
    if size == dev_dataset.NAME:
        dataset, _ = dev_dataset.load()
        rows = {key: dataset["rows"][key] for key in counts}
        refs = dataset["references"]
        questions_hash = digest(lines([row for items in rows.values() for row in items]))
        references_hash = digest(lines([{"id": uid, "answer": answer} for uid, answer in sorted(refs.items())]))
    if {key: len(items) for key, items in rows.items()} != counts:
        raise ValueError(f"Unexpected AIME or MMLU-Pro task counts in the {size} panel")
    ids = [row["id"] for items in rows.values() for row in items]
    if len(set(ids)) != len(ids) or not set(ids) <= refs.keys():
        raise ValueError("Missing or duplicate standalone task identities")
    protocol = {
        "panel": size,
        "questions_sha256": questions_hash,
        "references_sha256": references_hash,
        "seed_policy": archived_protocol["seed_policy"],
        "mmlu_pro_extraction": True,
    }
    if size in ("half", dev_dataset.NAME):
        protocol["task_ids"] = ids
    return rows, {key: refs[key] for key in ids}, protocol


def run_knowledge(url, model, folder, knowledge, identity):
    from evaluate import BUDGET, correct, save
    from panel_http import post_item

    rows, refs, protocol = knowledge
    folder.mkdir(parents=True, exist_ok=True)
    plan = {**protocol, **identity, "seed": SEED, "sampling": SAMPLING}
    manifest = folder / "protocol.json"
    if manifest.exists():
        if read(manifest) != plan:
            raise ValueError("Standalone response cache belongs to a different evaluation")
    elif any(folder.iterdir()):
        raise ValueError("Standalone responses require their original protocol")
    else:
        save(manifest, plan)

    def score_item(row):
        key, source = row["id"], row["source"]
        path = folder / (key + ".json")
        cached = path.exists()
        response = read(path) if cached else post_item(url, model, row, BUDGET[source])
        if response["id"] != key:
            raise ValueError(f"Standalone response ID differs from task {key}")
        if not cached:
            save(path, response)
        accepted = correct(
            source, response["answer"], refs[key], mmlu_pro_extraction=True, finish_reason=response["finish_reason"]
        )
        return source, key, int(accepted)

    scores = {key: {} for key in rows}
    with ThreadPoolExecutor(max_workers=16) as pool:
        for source, key, score in pool.map(score_item, (row for items in rows.values() for row in items)):
            scores[source][key] = score
    return scores


def served_alias(weights, depth):
    return f"gemma-{weights[:16]}-p{depth}"


def run_depth(
    checkpoint,
    weights,
    depth,
    folder,
    *,
    knowledge=None,
    candidate_panel=None,
    devices=None,
    support_prompt_version=support_prompt.SUPPORT_ROLE_GUIDANCE_VERSION,
    research_tool_budget=DEFAULT_TOOL_BUDGET,
    research_section_mode=DEFAULT_SECTION_MODE,
    appworld_mode=DEFAULT_APPWORLD_MODE,
    domains=DOMAINS,
    seed=SEED,
    port=None,
):
    scores_path = folder / "scores.json"
    agent_only = candidate_panel == dev_dataset.V3_NAME
    if seed != SEED and (not agent_only or knowledge is not None):
        raise ValueError("Only Dev v3.0 agent trials support a custom seed")
    rows = panel(size=candidate_panel) if knowledge is not None or agent_only else None
    if rows is not None:
        rows = {key: rows[key] for key in domains}
    if knowledge is not None:
        rows |= knowledge[0]
    identity = {"depth": depth, "weights_sha256": weights} if rows is not None else None
    uses_pinned_panel = candidate_panel in dev_dataset.PANEL_NAMES
    agent_prompt = support_prompt.guidance_identity(support_prompt_version) if uses_pinned_panel else None
    score_identity = dict(identity or {})
    if agent_prompt is not None:
        score_identity["support_agent_prompt"] = agent_prompt
    if "research" in domains and research_section_mode not in SECTION_MODES:
        raise ValueError(f"Unknown AgentHop section mode: {research_section_mode}")
    if "app" in domains and appworld_mode not in APPWORLD_PROMPTS:
        raise ValueError(f"Unknown AppWorld mode: {appworld_mode}")
    if scores_path.exists():
        cached = read(scores_path)
        if cached.get("research_tool_budget", DEFAULT_TOOL_BUDGET) != research_tool_budget:
            raise ValueError(f"Cached scores use a different Research tool budget at {scores_path}")
        if "research" in domains and cached.get("research_section_mode", "strict") != research_section_mode:
            raise ValueError(f"Cached scores use a different AgentHop section mode at {scores_path}")
        if "app" in domains and cached.get("appworld_mode", "original") != appworld_mode:
            raise ValueError(f"Cached scores use a different AppWorld mode at {scores_path}")
        return read_depth_scores(scores_path, rows, score_identity, seed=seed)
    if "app" in domains:
        score_identity["appworld_mode"] = appworld_mode
    if "research" in domains:
        score_identity["research_section_mode"] = research_section_mode
    if research_tool_budget != DEFAULT_TOOL_BUDGET:
        score_identity["research_tool_budget"] = research_tool_budget

    from agent_eval import AGENTS, USER_PORT, python_for, server
    from agents import support
    from evaluate import save

    started = time.monotonic()
    folder.mkdir(parents=True, exist_ok=True)
    alias = served_alias(weights, depth)
    port = 18761 + depth if port is None else port
    devices = devices or str(depth - 1)
    architecture, _, context, layers, shared, recurrent, max_passes = model_layout(checkpoint)
    if not 1 <= depth <= max_passes:
        raise ValueError(f"Checkpoint supports depths 1 through {max_passes}.")
    stock = architecture == STOCK_E4B_ARCHITECTURE
    launcher = HERE / ("agents/serve.sh" if stock else "looped/vllm_serve.sh")
    cmd = ["bash", str(launcher), str(checkpoint), alias, str(port), devices, "e4b" if stock else str(depth)]
    if agent_only:
        cmd = ["env", "HALO_REPORT_CACHED_PROMPT_TOKENS=1", *cmd]
    log = folder / "server.log"
    offset = log.stat().st_size if log.exists() else 0
    slots = layers - shared + recurrent * (depth - 1)
    sequences = DEV_V2_CONCURRENCY if uses_pinned_panel else 16
    launching = time.monotonic()
    with server(
        checkpoint, alias, port, devices, log, images=False, sequences_per_replica=sequences, launch_command=cmd
    ) as url:
        startup_seconds = time.monotonic() - launching
        if support.model_identity(url, alias) != {"id": alias, "root": str(checkpoint), "max_model_len": context}:
            raise ValueError(f"Unexpected served model at {url}")
        if not stock:
            with log.open("rb") as stream:
                stream.seek(offset)
                expected = f"Looped Gemma: {depth} passes, {layers} physical layers, {slots} independent KV slots."
                if expected.encode() not in stream.read():
                    raise ValueError(f"Serving engine did not confirm depth {depth}")

        def run_trial(key):
            out = folder / f"seed-{seed}" / key
            out.mkdir(parents=True, exist_ok=True)
            env = {
                **os.environ,
                "PYTHONPATH": os.pathsep.join([str(AGENTS), str(HERE), os.getenv("PYTHONPATH", "")]),
                "HALO_EVAL_CHECKPOINT_SHA256": weights,
                "HALO_TAU2_USER_MODEL": "gemma-base",
                "HALO_TAU2_USER_BASE_URL": f"http://127.0.0.1:{USER_PORT}/v1",
            }
            command = [
                python_for(key),
                __file__,
                "--worker",
                key,
                "--seed",
                str(seed),
                "--checkpoint",
                str(checkpoint),
                "--output",
                str(out),
                "--model",
                alias,
                "--base-url",
                url,
            ]
            if candidate_panel is not None:
                command.append(f"--{candidate_panel}-panel")
            if key == "support" and agent_prompt is not None:
                command.extend(("--support-prompt-version", support_prompt_version))
            if key == "research":
                command.extend(("--research-tool-budget", str(research_tool_budget)))
                command.extend(("--research-section-mode", research_section_mode))
            if key == "app":
                command.extend(("--appworld-mode", appworld_mode))
            with (out / "worker.log").open("ab") as handle:
                subprocess.run(command, env=env, check=True, stdout=handle, stderr=subprocess.STDOUT)
            if (
                key == "support" and agent_prompt is not None
                and read(out / "support-protocol.json").get("support_agent_prompt") != agent_prompt
            ):
                raise ValueError(f"Support worker used a different agent prompt at {out}")
            score_file = "pilot-scores.json" if key == "app" and candidate_panel is None else "scores.json"
            result = read(out / score_file)
            if key == "research" and result.get("section_mode", "strict") != research_section_mode:
                raise ValueError(f"Research worker used a different AgentHop section mode at {out}")
            if key == "app" and (
                result.get("appworld_mode") != appworld_mode
                or result.get("prompt_sha256") != APPWORLD_PROMPTS[appworld_mode]
            ):
                raise ValueError(f"AppWorld worker used a different prompt or mode at {out}")
            return result["scores"]

        with ThreadPoolExecutor(max_workers=len(domains) + int(knowledge is not None)) as pool:
            agent_scores = {key: pool.submit(run_trial, key) for key in domains}
            standalone = (
                pool.submit(run_knowledge, url, alias, folder / f"seed-{SEED}/knowledge", knowledge, identity)
                if knowledge is not None
                else None
            )
            scores = {key: result.result() for key, result in agent_scores.items()}
            if standalone is not None:
                scores.update(standalone.result())
    validate_scores(scores, rows)
    save(
        folder / "timing.json",
        {"elapsed_seconds_this_invocation": time.monotonic() - started, "server_startup_seconds": startup_seconds},
    )
    save(scores_path, {"metric": METRIC, "seed": seed, "scores": scores, **score_identity})
    return scores


def validate_scores(scores, rows=None):
    rows = panel() if rows is None else rows
    if scores.keys() != rows.keys():
        raise ValueError("Expected all selected evaluation benchmarks")
    for key, items in rows.items():
        if set(scores[key]) != {r["id"] for r in items} or any(x not in (0, 1) for x in scores[key].values()):
            raise ValueError(f"Invalid or incomplete official rewards for {key}")


def read_depth_scores(path, rows=None, identity=None, *, seed=SEED):
    record = read(path)
    if record.get("metric") != METRIC or record.get("seed") != seed:
        raise ValueError(f"Expected {METRIC} scores for seed {seed} at {path}")
    if identity and any(record.get(k) != value for k, value in identity.items()):
        raise ValueError(f"Cached scores use a different checkpoint, depth, or support prompt at {path}")
    scores = record["scores"]
    validate_scores(scores, rows)
    return scores


def comparison(before, after, rows=None, labels=("step0", "step20")):
    rows = panel() if rows is None else rows
    validate_scores(before, rows)
    validate_scores(after, rows)
    result = {}
    baseline_label, candidate_label = labels
    for key, items in rows.items():
        task_scores = {}
        for row in items:
            uid = row["id"]
            prior, current = before[key][uid], after[key][uid]
            task_scores[uid] = {baseline_label: prior, candidate_label: current, "delta": current - prior}
        result[key] = {
            "tasks": len(items),
            "trials_per_checkpoint": len(items),
            "pass_at_1": {
                label: sum(pair[label] for pair in task_scores.values()) / len(items) for label in (*labels, "delta")
            },
            "per_task_pass_at_1": task_scores,
        }
    return result


def checkpoint_metrics(scores, rows):
    validate_scores(scores, rows)
    result = {}
    for key, items in rows.items():
        correct = sum(scores[key].values())
        result[key] = {"tasks": len(items), "correct": correct, "pass_at_1": correct / len(items)}
        if key == "support":
            by_domain = {}
            for row in items:
                by_domain.setdefault(row["domain"], []).append(scores[key][row["id"]])
            domain_rates = {name: sum(values) / len(values) for name, values in by_domain.items()}
            result[key].update(
                by_domain=domain_rates, macro_success_at_1=sum(domain_rates.values()) / len(domain_rates)
            )
    return result


def check_output_plan(output, plan):
    manifest = output / "plan.json"
    if manifest.exists():
        if read(manifest) != plan:
            raise ValueError("Output directory belongs to a different experiment")
    elif any(
        (output / name).exists()
        for name in ("step0", "step20", "baseline", "candidate", "p1", "p2", "p3", "summary.json")
    ):
        raise ValueError("Existing evaluation artifacts require their original plan")
    return manifest


def baseline_cache_plan(plan, baseline):
    paired_only = {"scored_episodes", "depths", "baseline_cache"}
    baseline_plan = {key: value for key, value in plan.items() if key not in paired_only}
    for key in ("checkpoints", "configs_sha256", "weights_sha256"):
        baseline_plan[key] = {baseline: plan[key][baseline]}
    payload = json.dumps(baseline_plan, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest(), baseline_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, help="Initial checkpoint for a paired evaluation")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--depths", nargs="+", type=int, choices=(1, 2, 3))
    parser.add_argument("--domains", nargs="+", choices=DOMAINS, help="Run only these domains of Dev v3.0")
    knowledge_options = parser.add_mutually_exclusive_group()
    knowledge_options.add_argument(
        "--include-knowledge",
        dest="knowledge_panel",
        action="store_const",
        const="extended",
        help="Add the extended AIME 2026 and MMLU-Pro development panel",
    )
    knowledge_options.add_argument("--knowledge-panel", choices=("quick", "extended"), help="Add AIME and MMLU-Pro")
    knowledge_options.add_argument(
        "--dev-v1.0-panel",
        "--half-panel",
        dest="candidate_panel",
        action="store_const",
        const="half",
        help="Evaluate just the candidate on fixed halves of five benchmarks",
    )
    knowledge_options.add_argument(
        "--full-panel",
        dest="candidate_panel",
        action="store_const",
        const="full",
        help="Evaluate just the candidate on all items of the five development benchmarks",
    )
    knowledge_options.add_argument(
        f"--{dev_dataset.NAME}-panel",
        dest="candidate_panel",
        action="store_const",
        const=dev_dataset.NAME,
        help="Evaluate the candidate on the fixed dev dataset v2.0",
    )
    knowledge_options.add_argument(
        f"--{dev_dataset.V3_NAME}-panel",
        dest="candidate_panel",
        action="store_const",
        const=dev_dataset.V3_NAME,
        help="Evaluate the candidate on the fixed τ², AgentHop and AppWorld development panel",
    )
    parser.add_argument("--baseline-cache", type=Path, help="Share compatible baseline results across checkpoints")
    parser.add_argument(
        "--appworld-mode",
        choices=APPWORLD_PROMPTS,
        default=DEFAULT_APPWORLD_MODE,
        help="Use the corrected AppWorld demonstration and date parsing, or the original environment",
    )
    parser.add_argument(
        "--research-section-mode",
        choices=SECTION_MODES,
        default=DEFAULT_SECTION_MODE,
        help="Accept exact AgentHop display labels (label) or use the original section parser (strict)",
    )
    parser.add_argument(
        "--research-tool-budget",
        type=int,
        help=f"AgentHop tool points per question (default: {DEFAULT_TOOL_BUDGET})",
    )
    parser.add_argument(
        "--preflight", action="store_true", help="verify available inputs without starting model servers"
    )
    parser.add_argument("--worker", choices=DOMAINS, help=argparse.SUPPRESS)
    parser.add_argument(
        "--support-prompt-version",
        choices=support_prompt.SUPPORT_ROLE_GUIDANCE_VERSIONS,
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--model", help=argparse.SUPPRESS)
    parser.add_argument("--base-url", help=argparse.SUPPRESS)
    args = parser.parse_args()
    agent_only = args.candidate_panel == dev_dataset.V3_NAME
    if args.seed not in (None, SEED) and not (agent_only and args.worker and 0 <= args.seed < 2**32):
        parser.error("Custom seeds require a Dev v3.0 agent worker and an unsigned 32-bit integer")
    if args.domains is not None and (not agent_only or args.worker):
        parser.error("--domains requires --dev-v3.0-panel and applies to the evaluation controller")
    domains = tuple(args.domains or DOMAINS)
    if len(set(domains)) != len(domains):
        parser.error("--domains must be unique")
    if args.support_prompt_version is None:
        args.support_prompt_version = support_prompt.SUPPORT_ROLE_GUIDANCE_VERSION
    if args.research_tool_budget is None:
        args.research_tool_budget = dev_dataset.V3_RESEARCH_TOOL_BUDGET if agent_only else DEFAULT_TOOL_BUDGET
    v3_prompts = (dev_dataset.V3_SUPPORT_PROMPT_VERSION, support_prompt.SUPPORT_ROLE_GUIDANCE_VERSION)
    if agent_only and args.support_prompt_version not in v3_prompts:
        parser.error(f"{dev_dataset.V3_NAME} requires one of the support prompts {v3_prompts}")
    if agent_only and args.research_tool_budget != dev_dataset.V3_RESEARCH_TOOL_BUDGET:
        parser.error(f"{dev_dataset.V3_NAME} uses {dev_dataset.V3_RESEARCH_TOOL_BUDGET} AgentHop tool points")
    if args.research_tool_budget < 1:
        parser.error("--research-tool-budget must be a positive integer")
    if args.worker not in (None, "research") and args.research_tool_budget != DEFAULT_TOOL_BUDGET:
        parser.error("--research-tool-budget applies only to Research")
    args.checkpoint = args.checkpoint.resolve()
    args.output = args.output.resolve()
    eval_hold = args.checkpoint.parent / f".hold-{args.checkpoint.name}-request"
    if not args.preflight and not args.worker and eval_hold.is_file():
        raise SystemExit(f"Milestone evaluation held at {args.checkpoint}")
    if args.worker:
        if args.seed is None:
            parser.error("Each evaluation worker requires a trial seed")
        worker(args)
        return
    # A controller started with older code already chose its prompt in the milestone directory name.
    milestone, _, version = args.output.name.rpartition("-support-")
    allowed_prompts = v3_prompts if agent_only else support_prompt.SUPPORT_ROLE_GUIDANCE_VERSIONS
    if milestone.startswith("eval-") and version in allowed_prompts:
        args.support_prompt_version = version
    from agent_eval import USER_PORT, python_for, server
    from evaluate import save, weights_digest
    from fetch import directory
    from run_selected_evals import BASE, BASE_DOMAINS, BASE_WEIGHTS, RUNS, sha

    if __package__:
        from .agents.serving import selected_eval_lock_path
    else:
        from agents.serving import selected_eval_lock_path

    if args.candidate_panel is not None and (args.baseline is not None or args.baseline_cache is not None):
        parser.error(f"--{args.candidate_panel}-panel scores only the candidate checkpoint")
    if args.baseline_cache is not None and args.knowledge_panel is None:
        parser.error("--baseline-cache requires --knowledge-panel or --include-knowledge")
    if args.candidate_panel is not None:
        paths = {"candidate": args.checkpoint}
    else:
        labels = ("baseline", "candidate") if args.knowledge_panel else ("step0", "step20")
        baseline = args.baseline or PHASE.parent / "models/looped-gemma-4-12B-it-split-qkv"
        paths = {labels[0]: baseline.resolve(), labels[1]: args.checkpoint}
    labels = tuple(paths)
    layouts = set()
    for path in paths.values():
        layouts.add(model_layout(path))
        index = read(path / "model.safetensors.index.json") if (path / "model.safetensors.index.json").exists() else {}
        for name in set(index.get("weight_map", {}).values()) or {"model.safetensors"}:
            if not (path / name).is_file():
                raise FileNotFoundError(path / name)
    if len(layouts) != 1:
        raise ValueError("The paired checkpoints require the same recurrent architecture and layout")
    architecture, _, context, _, _, _, max_passes = layouts.pop()
    stock = architecture == STOCK_E4B_ARCHITECTURE
    if args.depths is None:
        args.depths = [2] if max_passes == 2 else [1, 2, 3]
    if len(set(args.depths)) != len(args.depths):
        parser.error("Depths must be unique")
    if stock and args.depths != [1]:
        parser.error("Stock E4B requires --depths 1")
    if max(args.depths) > max_passes:
        parser.error(f"The checkpoint supports depths 1 through {max_passes}")
    full_rows = panel(size=args.candidate_panel)
    rows = {key: full_rows[key] for key in domains}
    for key in rows:
        python_for(key)
    agent_rows = rows
    knowledge = None
    knowledge_size = {"half": "half", "full": "extended", dev_dataset.NAME: dev_dataset.NAME}.get(
        args.candidate_panel, args.knowledge_panel
    )
    if knowledge_size:
        original_protocol = read(RUNS / f"{BASE}-extended.json")["protocol"]
        knowledge = knowledge_panel(original_protocol, knowledge_size)
        rows = rows | knowledge[0]
    devices = {depth: str(depth - 1) for depth in args.depths}
    if args.candidate_panel in dev_dataset.PANEL_NAMES:
        if stock or args.depths == [max_passes]:
            devices[args.depths[0]] = "0,1,2"
        elif max_passes == 2 and set(args.depths) == {1, 2}:
            devices[2] = "1,2"
    plan = {
        "checkpoints": {k: str(v) for k, v in paths.items()},
        "depths": args.depths,
        "context_tokens": context,
        "metric": METRIC,
        "seed": SEED,
        "research_tool_budget": args.research_tool_budget,
        **({"research_section_mode": args.research_section_mode} if "research" in domains else {}),
        **({"appworld_mode": args.appworld_mode} if "app" in domains else {}),
        "candidate_sampling": SAMPLING,
        "scored_episodes": len(paths) * len(args.depths) * sum(map(len, rows.values())),
        "configs_sha256": {k: sha(v / "config.json") for k, v in paths.items()},
        "implementations_sha256": {
            str(p.relative_to(HERE)): sha(p)
            for p in (
                Path(__file__).resolve(),
                HERE / ("agents/serve.sh" if stock else "looped/vllm_serve.sh"),
                HERE / "looped/vllm_plugin/vllm_looped_gemma.py",
                HERE / "looped/inkling_layout.py",
                HERE / "looped/vllm_plugin/split_reader_kernels.py",
                HERE / "looped/loop_readers.py",
                HERE / "agents/serving.py",
                HERE / "agents/support.py",
                HERE / "agents/research.py",
                HERE / "agents/run_app_react.py",
                HERE / "agents/app.py",
                HERE / "agents/app_react.py",
                HERE / "agents/appworld_world.py",
            )
        },
        "task_ids": {k: [r["id"] for r in v] for k, v in rows.items()},
    }
    if args.candidate_panel is not None:
        plan["panel"] = args.candidate_panel
        if args.candidate_panel in dev_dataset.PANEL_NAMES:
            _, plan["dev_dataset_sha256"] = dev_dataset.load(panel=args.candidate_panel)
            plan["appworld_max_episode_output_tokens"] = dev_dataset.APPWORLD_MAX_EPISODE_OUTPUT_TOKENS
            plan["support_customer_max_output_tokens"] = dev_dataset.SUPPORT_CUSTOMER_MAX_OUTPUT_TOKENS
            plan["support_agent_prompt"] = support_prompt.guidance_identity(args.support_prompt_version)
            plan["sequences_per_replica"] = DEV_V2_CONCURRENCY
            plan["research_workers"] = DEV_V2_CONCURRENCY
            plan["student_replicas_by_depth"] = {str(depth): len(gpus.split(",")) for depth, gpus in devices.items()}
            if agent_only:
                plan["research_cached_prompt_accounting"] = True
    else:
        archived = {}
        for key, items in agent_rows.items():
            full = read(BASE_DOMAINS[key] / "scores.json")["scores"]
            archived[key] = {row["id"]: full[row["id"]] for row in items}
        validate_scores(archived)
        # Archived scores are for reference. Only the two new runs enter the paired metrics.
        plan["archived_stock_research_section_mode"] = read(BASE_DOMAINS["research"] / "protocol.json").get(
            "section_mode", "strict"
        )
        model_is_e4b = architecture == "LoopedGemma4E4BForConditionalGeneration"
        plan["archived_stock_12b_it" if model_is_e4b else "archived_stock_it"] = archived
    if knowledge is not None:
        plan["knowledge_protocol"] = knowledge[2]
        plan["agent_protocols_sha256"] = {
            key: sha(BASE_DOMAINS[key] / ("support-protocol.json" if key == "support" else "protocol.json"))
            for key in DOMAINS
        }
        for name in ("panel.py", "evaluate.py", "panel_http.py", "answer_scoring.py"):
            plan["implementations_sha256"][name] = sha(HERE / name)
    if args.baseline_cache is not None:
        plan["baseline_cache"] = str(args.baseline_cache.resolve())
    if args.preflight:
        print(json.dumps(plan, indent=2))
        return
    if args.candidate_panel is None and paths[labels[0]] == paths[labels[1]]:
        parser.error("The measured checkpoint must differ from the initialization")
    os.environ["HALO_OPRD_ROLLOUT"] = "0"
    args.output.mkdir(exist_ok=True, parents=True)
    with selected_eval_lock_path(RUNS).open("a") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if not knowledge_size and not agent_only:
                raise
            print("Waiting for another selected evaluation on this host to release the GPU lease.", flush=True)
            fcntl.flock(lease, fcntl.LOCK_EX)
        weights = {key: weights_digest(path) for key, path in paths.items()}
        if weights_digest(directory("model")) != BASE_WEIGHTS:
            raise ValueError("Expected the original frozen customer weights")
        plan.update(weights_sha256=weights, customer_weights_sha256=BASE_WEIGHTS)
        manifest = check_output_plan(args.output, plan)
        save(manifest, plan)
        if (args.output / "summary.json").exists():
            return
        results = {}
        baseline_dir = None
        if args.baseline_cache is not None:
            cache_key, cache_plan = baseline_cache_plan(plan, labels[0])
            baseline_dir = args.baseline_cache.resolve() / cache_key
            baseline_dir.mkdir(exist_ok=True, parents=True)
            save(check_output_plan(baseline_dir, cache_plan), cache_plan)
        with server(directory("model"), "gemma-base", USER_PORT, "3", args.output / "customer.log", images=False):
            for label, checkpoint in paths.items():
                folder = baseline_dir if baseline_dir is not None and label == labels[0] else args.output / label
                with ThreadPoolExecutor(max_workers=len(args.depths)) as pool:
                    futures = {
                        p: pool.submit(
                            run_depth,
                            checkpoint,
                            weights[label],
                            p,
                            folder / f"p{p}",
                            knowledge=knowledge,
                            candidate_panel=args.candidate_panel,
                            devices=devices[p],
                            support_prompt_version=args.support_prompt_version,
                            research_tool_budget=args.research_tool_budget,
                            research_section_mode=args.research_section_mode,
                            appworld_mode=args.appworld_mode,
                            domains=domains,
                        )
                        for p in args.depths
                    }
                    results[label] = {p: f.result() for p, f in futures.items()}
        if args.candidate_panel is not None:
            metrics = {
                "panel": args.candidate_panel,
                "by_depth": {f"p{p}": checkpoint_metrics(results["candidate"][p], rows) for p in args.depths},
            }
            if "support_agent_prompt" in plan:
                metrics["support_agent_prompt"] = plan["support_agent_prompt"]
        else:
            metrics = {
                "paired": {
                    f"p{p}": comparison(results[labels[0]][p], results[labels[1]][p], rows, labels)
                    for p in args.depths
                }
            }
        save(
            args.output / "summary.json",
            {
                "metric": METRIC,
                "seed": SEED,
                "research_tool_budget": args.research_tool_budget,
                **({"research_section_mode": args.research_section_mode} if "research" in domains else {}),
                **({"appworld_mode": args.appworld_mode} if "app" in domains else {}),
                "weights_sha256": weights,
                "scores": results,
                **metrics,
            },
        )


if __name__ == "__main__":
    main()
