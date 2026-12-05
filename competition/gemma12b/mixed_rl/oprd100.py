"""Prepare and consume rounds for the 100-update, cross-model Gemma OPRD experiment."""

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
TEACHER = MODELS / "gemma-4-31B-it"
REFERENCE = MODELS / "gemma-4-12B-it"
RUN = BASE / "inkling-oprd100-split-qkv"
RECIPE = "inkling-oprd100-split-qkv-31bit-minus-12bit-v1"
STUDENT_REFERENCE_RECIPE = "inkling-oprd100-split-qkv-31bit-minus-student-v1"
REVERSE_KL_RECIPE = "inkling-oprd100-split-qkv-31bit-reverse-kl-v1"
REFERENCE_SOURCES = ("checkpoint", "student")
GUIDANCE_DIRECTIONS = ("logit-delta", "reverse-kl")
PREFIX_REUSE_MODES = ("all", "nested", "frozen", "off")
REPLAY_OFFLOAD_MODES = ("adaptive", "host")
UPDATES = 100
ANNEAL = 45
LR_WARMUP = 5
PEAK_LR = 5e-6
SUPPORT_TOP_K = 100
EVAL_UPDATE = 20
EVAL_FOLDER = "eval-20-mean4"


def run_settings(run_dir, reference_source, guidance_direction="logit-delta"):
    if reference_source not in REFERENCE_SOURCES:
        raise ValueError(f"Unknown reference source: {reference_source}")
    if guidance_direction not in GUIDANCE_DIRECTIONS:
        raise ValueError(f"Unknown guidance direction: {guidance_direction}")
    if guidance_direction == "reverse-kl":
        if reference_source != "student":
            raise ValueError("Reverse-KL guidance requires --reference-source student.")
        return (run_dir or RUN.with_name(f"{RUN.name}-student-ref-reverse-kl")).resolve(), REVERSE_KL_RECIPE
    if reference_source == "student":
        return (run_dir or RUN.with_name(f"{RUN.name}-student-ref")).resolve(), STUDENT_REFERENCE_RECIPE
    return (run_dir or RUN).resolve(), RECIPE


def schedule(update):
    """One-based optimizer update; empty rollout rounds do not advance either schedule."""
    if type(update) is not int or not 1 <= update <= UPDATES:
        raise ValueError(f"Expected an optimizer update from 1 through {UPDATES}")
    return {
        "lr": PEAK_LR * min(update / LR_WARMUP, 1.0),
        "lambda_plus": 0.5 * max(0, ANNEAL - update) / (ANNEAL - 1),
        "lambda_minus": 0.0,
    }


def draw_next(checkpoints, run_dir):
    if checkpoints.update >= UPDATES:
        raise ValueError("The 100-update run is complete")
    release, tasks = catalog()
    manifest = draw(release, tasks, policy_revision(checkpoints.student), checkpoints.next_round)
    folder = run_dir / "rounds" / f"round-{checkpoints.next_round}"
    path = folder / "round.json"
    if path.exists() and json.loads(path.read_bytes()) != manifest:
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
            }
        )
    )


def updater_command(
    folder,
    student,
    output,
    update,
    *,
    reference_source="checkpoint",
    guidance_direction="logit-delta",
    prefix_reuse="all",
    replay_offload="adaptive",
):
    rates = schedule(update)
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


def evaluate20(run_dir):
    checkpoint = run_dir / "checkpoints" / f"update-{EVAL_UPDATE}"
    if not (checkpoint / "oprd_update.json").is_file():
        raise ValueError("Quick evaluation requires the published update-20 checkpoint")
    # Start evaluation in a new process after the updater releases all three model contexts.
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "competition/gemma12b/oprd_quick_eval.py"),
            "--baseline",
            str(STUDENT),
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
    reference_source = getattr(args, "reference_source", "checkpoint")
    guidance_direction = getattr(args, "guidance_direction", "logit-delta")
    prefix_reuse = getattr(args, "prefix_reuse", "all")
    replay_offload = getattr(args, "replay_offload", "adaptive")
    run_dir, recipe = run_settings(args.run_dir, reference_source, guidance_direction)
    if args.command == "plan":
        print(
            json.dumps(
                {
                    "student": str(STUDENT),
                    "teacher": str(TEACHER),
                    "reference_source": reference_source,
                    "guidance_direction": guidance_direction,
                    "prefix_reuse": prefix_reuse,
                    "replay_offload": replay_offload,
                    "teacher_reference": str(REFERENCE) if reference_source == "checkpoint" else None,
                    "run_dir": str(run_dir),
                    "updates": UPDATES,
                    "rollout_sampling": {"thinking": True, "temperature": 1.0, "top_p": 1.0, "top_k": -1},
                    "eval_sampling": {"thinking": True, "temperature": 1.0, "top_p": 0.95, "top_k": 64},
                    "support_top_k": SUPPORT_TOP_K,
                    "loop_backprop_passes": 0,
                    "milestones": {i: schedule(i) for i in (1, 5, 20, 44, 45, 100)},
                },
                indent=2,
            )
        )
        return
    with checkpoint_run(run_dir, STUDENT, recipe) as checkpoints:
        if args.command == "draw":
            draw_next(checkpoints, run_dir)
        elif args.command == "evaluate20":
            evaluate20(run_dir)
        else:
            folder = run_dir / "rounds" / f"round-{args.round_index}"
            manifest = json.loads((folder / "round.json").read_bytes())
            if manifest["step"] != args.round_index:
                raise ValueError("Round number differs from the stored draw")
            if args.round_index >= checkpoints.next_round and checkpoints.update >= UPDATES:
                raise ValueError("The 100-update run is complete")
            if checkpoints.update == EVAL_UPDATE and not (run_dir / EVAL_FOLDER / "summary.json").is_file():
                evaluate20(run_dir)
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
                    ),
                    cwd=ROOT,
                    check=True,
                )
                checkpoints.finish_round()
            if checkpoints.update == EVAL_UPDATE and not (run_dir / EVAL_FOLDER / "summary.json").is_file():
                evaluate20(run_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--reference-source", choices=REFERENCE_SOURCES, default="checkpoint")
    parser.add_argument("--guidance-direction", choices=GUIDANCE_DIRECTIONS, default="logit-delta")
    parser.add_argument("--prefix-reuse", choices=PREFIX_REUSE_MODES, default="all")
    parser.add_argument("--replay-offload", choices=REPLAY_OFFLOAD_MODES, default="adaptive")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "draw", "evaluate20"):
        commands.add_parser(name)
    commands.add_parser("update").add_argument("round_index", type=int)
    run(parser.parse_args())
