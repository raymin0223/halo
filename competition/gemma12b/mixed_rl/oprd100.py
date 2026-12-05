"""Prepare and consume rounds for the cross-model Gemma OPRD experiments."""

# ruff: noqa: T201
import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from competition.gemma12b.mixed_rl.oprd_checkpoints import checkpoint_run
from competition.gemma12b.mixed_rl.oprd_replay import policy_revision
from competition.gemma12b.mixed_rl.pool import BASE, ROOT, actor_rows, atomic, canonical, catalog, digest, draw

MODELS = ROOT / "private_record/models"
STUDENT = MODELS / "looped-gemma-4-12B-it-split-qkv"
E4B_STUDENT = MODELS / "looped-gemma-4-E4B-it"
STUDENT_MODELS = ("12b", "e4b")
TEACHER = MODELS / "gemma-4-31B-it"
REFERENCE = MODELS / "gemma-4-12B-it"
RUN = BASE / "inkling-oprd100-split-qkv"
E4B_RUN = BASE / "inkling-e4b-oprd75-research-31b-labels"
E4B_RECIPE = "inkling-e4b-oprd75-31bit-reverse-kl-v1"
E4B_RELEASE = "5b0bf9737c75442ead13e308a71d883637484456c9d7d61cc28dc7c89506793d"
RECIPE = "inkling-oprd100-split-qkv-31bit-minus-12bit-v1"
STUDENT_REFERENCE_RECIPE = "inkling-oprd100-split-qkv-31bit-minus-student-v1"
REVERSE_KL_RECIPE = "inkling-oprd100-split-qkv-31bit-reverse-kl-v1"
REFERENCE_SOURCES = ("checkpoint", "student")
GUIDANCE_DIRECTIONS = ("logit-delta", "reverse-kl")
PREFIX_REUSE_MODES = ("all", "nested", "frozen", "off")
REPLAY_OFFLOAD_MODES = ("adaptive", "host")
UPDATES = 100
E4B_UPDATES = 75
ANNEAL = 45
LR_WARMUP = 5
PEAK_LR = 5e-6
E4B_PEAK_LR = 1e-6
SUPPORT_TOP_K = 100
EVAL_UPDATE = 20
EVAL_FOLDER = "eval-20-mean4"


def student_checkpoint(student_model):
    return {"12b": STUDENT, "e4b": E4B_STUDENT}[student_model]


def update_limit(student_model):
    return {"12b": UPDATES, "e4b": E4B_UPDATES}[student_model]


def resolve_guidance(student_model, reference_source=None, guidance_direction=None):
    if student_model not in STUDENT_MODELS:
        raise ValueError(f"Unknown student model: {student_model}")
    if reference_source is None:
        reference_source = "student" if student_model == "e4b" else "checkpoint"
    if guidance_direction is None:
        guidance_direction = "reverse-kl" if student_model == "e4b" else "logit-delta"
    if reference_source not in REFERENCE_SOURCES:
        raise ValueError(f"Unknown reference source: {reference_source}")
    if guidance_direction not in GUIDANCE_DIRECTIONS:
        raise ValueError(f"Unknown guidance direction: {guidance_direction}")
    if student_model == "e4b" and (reference_source, guidance_direction) != ("student", "reverse-kl"):
        raise ValueError("The E4B recipe requires --reference-source student and --guidance-direction reverse-kl.")
    if guidance_direction == "reverse-kl" and reference_source != "student":
        raise ValueError("Reverse-KL guidance requires --reference-source student.")
    return reference_source, guidance_direction


def run_settings(run_dir, reference_source=None, guidance_direction=None, *, student_model="12b"):
    reference_source, guidance_direction = resolve_guidance(student_model, reference_source, guidance_direction)
    if student_model == "e4b":
        return (run_dir or E4B_RUN).resolve(), E4B_RECIPE
    if guidance_direction == "reverse-kl":
        return (run_dir or RUN.with_name(f"{RUN.name}-student-ref-reverse-kl")).resolve(), REVERSE_KL_RECIPE
    if reference_source == "student":
        return (run_dir or RUN.with_name(f"{RUN.name}-student-ref")).resolve(), STUDENT_REFERENCE_RECIPE
    return (run_dir or RUN).resolve(), RECIPE


def schedule(update, *, student_model="12b"):
    """One-based optimizer update. Empty rollout rounds do not advance either schedule."""
    limit = update_limit(student_model)
    if type(update) is not int or not 1 <= update <= limit:
        raise ValueError(f"Expected an optimizer update from 1 through {limit}")
    peak_lr = E4B_PEAK_LR if student_model == "e4b" else PEAK_LR
    return {
        "lr": peak_lr * min(update / LR_WARMUP, 1.0),
        "lambda_plus": 0.5 * max(0, ANNEAL - update) / (ANNEAL - 1),
        "lambda_minus": 0.0,
    }


def draw_next(checkpoints, run_dir, *, student_model="12b"):
    limit = update_limit(student_model)
    if checkpoints.update >= limit:
        raise ValueError(f"The {limit}-update run is complete")
    folder = run_dir / "rounds" / f"round-{checkpoints.next_round}"
    path = folder / "round.json"
    previous = json.loads(path.read_bytes()) if path.exists() else None
    default_release = E4B_RELEASE if student_model == "e4b" else None
    release, tasks = catalog(previous["release"] if previous is not None else default_release)
    manifest = draw(release, tasks, policy_revision(checkpoints.student), checkpoints.next_round)
    if previous is not None and previous != manifest:
        raise ValueError(f"A different draw already exists at {path}")
    atomic(path, canonical(manifest))
    atomic(folder / "actor.jsonl", b"".join(canonical(r) + b"\n" for r in actor_rows(manifest, tasks)))
    print(
        json.dumps(
            {
                "manifest": str(path),
                "actors": str(folder / "actor.jsonl"),
                "student": str(checkpoints.student),
                "planned_update": checkpoints.update + 1,
                "release": release,
            }
        )
    )


def updater_command(
    folder,
    student,
    output,
    update,
    *,
    reference_source=None,
    guidance_direction=None,
    prefix_reuse="all",
    replay_offload="adaptive",
    student_model="12b",
):
    reference_source, guidance_direction = resolve_guidance(student_model, reference_source, guidance_direction)
    rates = schedule(update, student_model=student_model)
    reference_args = (
        ["--reference-source", "student"] if reference_source == "student" else ["--reference", str(REFERENCE)]
    )
    return [
        sys.executable,
        "-m",
        "competition.gemma12b.mixed_rl.oprd_update",
        "update",
        "--student",
        str(student),
        "--teacher",
        str(TEACHER),
        *reference_args,
        "--guidance-direction",
        guidance_direction,
        "--prefix-reuse",
        prefix_reuse,
        "--replay-offload",
        replay_offload,
        "--round",
        str(folder / "round.json"),
        "--receipts",
        str(folder / "receipts.jsonl"),
        "--graded",
        str(folder / "graded.json"),
        "--output",
        str(output),
        "--lr",
        str(rates["lr"]),
        "--strength",
        str(rates["lambda_plus"]),
        "--negative-scale",
        str(rates["lambda_minus"]),
        "--support-top-k",
        str(SUPPORT_TOP_K),
        "--require-full-sampling",
        "--full-loop-backprop",
        "--parallel-students",
    ]


def evaluate20(run_dir, *, student_model="12b"):
    checkpoint = run_dir / "checkpoints" / f"update-{EVAL_UPDATE}"
    if not (checkpoint / "oprd_update.json").is_file():
        raise ValueError("Quick evaluation requires the published update-20 checkpoint")
    # Start evaluation in a new process after the updater releases all three model contexts.
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "competition/gemma12b/oprd_quick_eval.py"),
            "--baseline",
            str(student_checkpoint(student_model)),
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(run_dir / EVAL_FOLDER),
        ],
        cwd=ROOT,
        check=True,
    )


class GraderUnavailable(RuntimeError):
    """Every gradable problem in a domain failed with a common infrastructure error."""


def ensure_grading_healthy(graded):
    """A domain can be entirely tied, or have individual invalid tasks, and still be healthy."""
    by_domain = defaultdict(list)
    for group in graded["groups"]:
        by_domain[group["domain"]].append(group)
    for domain, groups in by_domain.items():
        if any(g["status"] != "invalid_group" for g in groups):
            continue
        shared = None
        for group in groups:
            errors = {o["error"] for o in group["outcomes"] if "error" in o}
            if errors == {"upstream_infrastructure_error"}:
                continue  # Collection already handles issues with unavailable fixtures.
            failures = {
                e
                for e in errors
                if e.startswith(
                    (
                        "ModuleNotFoundError:",
                        "ImportError:",
                        "FileNotFoundError:",
                        "PermissionError:",
                        "OSError:",
                        "ConnectionError:",
                        "ConnectionRefusedError:",
                        "BrokenPipeError:",
                        "TimeoutError:",
                        "TimeoutExpired:",
                        "MemoryError:",
                        "OperationalError:",
                    )
                )
                or ("worker" in e.lower() and e.startswith("RuntimeError:"))
                or e == "ValueError: Customer or model backend error"
            }
            shared = failures if shared is None else shared & failures
        if shared:
            raise GraderUnavailable(f"{domain} grader unavailable across all gradable problems: {sorted(shared)}")


def run(args):
    student_model = getattr(args, "student_model", "12b")
    reference_source, guidance_direction = resolve_guidance(
        student_model, getattr(args, "reference_source", None), getattr(args, "guidance_direction", None)
    )
    prefix_reuse = getattr(args, "prefix_reuse", "all")
    replay_offload = getattr(args, "replay_offload", "adaptive")
    run_dir, recipe = run_settings(args.run_dir, reference_source, guidance_direction, student_model=student_model)
    limit = update_limit(student_model)
    if args.command == "plan":
        print(
            json.dumps(
                {
                    "student": str(student_checkpoint(student_model)),
                    "teacher": str(TEACHER),
                    "reference_source": reference_source,
                    "guidance_direction": guidance_direction,
                    "prefix_reuse": prefix_reuse,
                    "replay_offload": replay_offload,
                    "teacher_reference": str(REFERENCE) if reference_source == "checkpoint" else None,
                    "run_dir": str(run_dir),
                    "recipe": recipe,
                    "release": E4B_RELEASE if student_model == "e4b" else None,
                    "problems_per_round": 16,
                    "rollouts_per_problem": 8,
                    "updates": limit,
                    "rollout_sampling": {"thinking": True, "temperature": 1.0, "top_p": 1.0, "top_k": -1},
                    "eval_sampling": {"thinking": True, "temperature": 1.0, "top_p": 0.95, "top_k": 64},
                    "support_top_k": SUPPORT_TOP_K,
                    "loop_backprop_passes": 0,
                    "milestones": {i: schedule(i, student_model=student_model) for i in (1, 5, 20, 44, 45, limit)},
                },
                indent=2,
            )
        )
        return
    with checkpoint_run(run_dir, student_checkpoint(student_model), recipe) as checkpoints:
        if args.command == "draw":
            draw_next(checkpoints, run_dir, student_model=student_model)
        elif args.command == "evaluate20":
            evaluate20(run_dir, student_model=student_model)
        else:
            folder = run_dir / "rounds" / f"round-{args.round_index}"
            manifest = json.loads((folder / "round.json").read_bytes())
            if manifest["step"] != args.round_index:
                raise ValueError("Round number differs from the stored draw")
            if args.round_index >= checkpoints.next_round and checkpoints.update >= limit:
                raise ValueError(f"The {limit}-update run is complete")
            if checkpoints.update == EVAL_UPDATE and not (run_dir / EVAL_FOLDER / "summary.json").is_file():
                evaluate20(run_dir, student_model=student_model)
            if args.round_index == checkpoints.next_round:
                grade_path = folder / "graded.json"
                graded_bytes = grade_path.read_bytes()
                try:
                    ensure_grading_healthy(json.loads(graded_bytes))
                except GraderUnavailable:
                    grade_path.replace(folder / f"graded.outage-{digest(graded_bytes)}.json")
                    raise
            output = checkpoints.begin_round(manifest)
            if output is not None:
                subprocess.run(
                    updater_command(
                        folder,
                        checkpoints.student,
                        output,
                        checkpoints.update + 1,
                        reference_source=reference_source,
                        guidance_direction=guidance_direction,
                        prefix_reuse=prefix_reuse,
                        replay_offload=replay_offload,
                        student_model=student_model,
                    ),
                    cwd=ROOT,
                    check=True,
                )
                checkpoints.finish_round()
            if checkpoints.update == EVAL_UPDATE and not (run_dir / EVAL_FOLDER / "summary.json").is_file():
                evaluate20(run_dir, student_model=student_model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--student-model", choices=STUDENT_MODELS, default="12b")
    parser.add_argument("--reference-source", choices=REFERENCE_SOURCES)
    parser.add_argument("--guidance-direction", choices=GUIDANCE_DIRECTIONS)
    parser.add_argument("--prefix-reuse", choices=PREFIX_REUSE_MODES, default="all")
    parser.add_argument("--replay-offload", choices=REPLAY_OFFLOAD_MODES, default="adaptive")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "draw", "evaluate20"):
        commands.add_parser(name)
    commands.add_parser("update").add_argument("round_index", type=int)
    run(parser.parse_args())
