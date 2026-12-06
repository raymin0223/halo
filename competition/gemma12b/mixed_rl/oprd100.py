"""Prepare and consume rounds for the cross-model Gemma OPRD experiments."""

# ruff: noqa: T201
import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from competition.gemma12b.mixed_rl.grading_diagnostics import GradingDiagnostics
from competition.gemma12b.mixed_rl.oprd_checkpoints import PERMANENT_UPDATE_INTERVAL, checkpoint_run
from competition.gemma12b.mixed_rl.oprd_replay import policy_revision
from competition.gemma12b.mixed_rl.pool import (
    BASE,
    DOMAINS,
    NON_SWE_DOMAINS,
    ROOT,
    actor_rows,
    atomic,
    canonical,
    catalog,
    digest,
    draw,
    publish,
    release_path,
)
from competition.gemma12b.mixed_rl.routing import DORY_ROUTING, VERSION, RouteLabels, e4b_depth_counts
from competition.gemma12b.mixed_rl.routing_scores import RoutingScores, materialize

MODELS = ROOT / "private_record/models"
TRAINING_RUNTIME = ROOT / "private_record/.venv-b200"
STUDENT = MODELS / "looped-gemma-4-12B-it-split-qkv"
E4B_STUDENT = MODELS / "looped-gemma-4-E4B-it"
E4B_DORY_STUDENT = MODELS / "dory-gemma-4-E4B-it"
E4B_STUDENT_MODELS = ("e4b", "e4b-dory")
STUDENT_MODELS = ("12b", *E4B_STUDENT_MODELS)
TEACHER = MODELS / "gemma-4-31B-it"
REFERENCE = MODELS / "gemma-4-12B-it"
RUN = BASE / "inkling-oprd100-split-qkv"
E4B_RUN = BASE / "inkling-e4b-oprd100"
E4B_DORY_RUN = BASE / "dory-e4b-oprd100"
# Saved checkpoints use this recipe ID to validate ownership on resume.
E4B_RECIPE = "inkling-e4b-oprd75-31bit-reverse-kl-v1"
E4B_DORY_RECIPE = "dory-e4b-oprd100-31bit-reverse-kl-v1"
E4B_RELEASE = "ebca7e82239b26ff2f4fb60e20465429fdd3cc0ef663fbe7df894d44633623df"
RECIPE = "inkling-oprd100-split-qkv-31bit-minus-12bit-v1"
STUDENT_REFERENCE_RECIPE = "inkling-oprd100-split-qkv-31bit-minus-student-v1"
REVERSE_KL_RECIPE = "inkling-oprd100-split-qkv-31bit-reverse-kl-v1"
REFERENCE_SOURCES = ("checkpoint", "student")
GUIDANCE_DIRECTIONS = ("logit-delta", "reverse-kl")
PREFIX_REUSE_MODES = ("all", "nested", "frozen", "off")
REPLAY_OFFLOAD_MODES = ("adaptive", "host")
UPDATES = 100
E4B_UPDATES = 100
DEFAULT_ROUND_SIZES = {"12b": 16, **dict.fromkeys(E4B_STUDENT_MODELS, 32)}
ROUND_SIZES = tuple(dict.fromkeys(DEFAULT_ROUND_SIZES.values()))
ANNEAL = 45
LR_WARMUP = 5
PEAK_LR = 5e-6
E4B_PEAK_LR = 1e-6
E4B_WEIGHT_DECAY = 0.01
SUPPORT_TOP_K = 100
EVAL_DEPTHS = (1, 2, 3)
EVAL_PANEL = "half"
NO_SWE_RECOVERY_INTERVAL = 5


def student_checkpoint(student_model):
    return {"12b": STUDENT, "e4b": E4B_STUDENT, "e4b-dory": E4B_DORY_STUDENT}[student_model]


def update_limit(student_model):
    return {"12b": UPDATES, **dict.fromkeys(E4B_STUDENT_MODELS, E4B_UPDATES)}[student_model]


def resolve_guidance(student_model, reference_source=None, guidance_direction=None):
    if student_model not in STUDENT_MODELS:
        raise ValueError(f"Unknown student model: {student_model}")
    e4b = student_model in E4B_STUDENT_MODELS
    if reference_source is None:
        reference_source = "student" if e4b else "checkpoint"
    if guidance_direction is None:
        guidance_direction = "reverse-kl" if e4b else "logit-delta"
    if reference_source not in REFERENCE_SOURCES:
        raise ValueError(f"Unknown reference source: {reference_source}")
    if guidance_direction not in GUIDANCE_DIRECTIONS:
        raise ValueError(f"Unknown guidance direction: {guidance_direction}")
    if e4b and (reference_source, guidance_direction) != ("student", "reverse-kl"):
        raise ValueError("The E4B recipe requires --reference-source student and --guidance-direction reverse-kl.")
    if guidance_direction == "reverse-kl" and reference_source != "student":
        raise ValueError("Reverse-KL guidance requires --reference-source student.")
    return reference_source, guidance_direction


def resolve_round_size(student_model, problems_per_round=None):
    default = DEFAULT_ROUND_SIZES[student_model]
    if problems_per_round is None:
        return default
    if problems_per_round not in ROUND_SIZES:
        raise ValueError("--problems-per-round must be 16 or 32")
    if student_model == "12b" and problems_per_round != default:
        raise ValueError("32 problems per round requires --student-model e4b or e4b-dory")
    return problems_per_round


def resolve_screen_filter(student_model, exclude_zero_of_eight):
    return student_model in E4B_STUDENT_MODELS if exclude_zero_of_eight is None else exclude_zero_of_eight


def run_settings(
    run_dir,
    reference_source=None,
    guidance_direction=None,
    *,
    student_model="12b",
    problems_per_round=None,
    exclude_zero_of_eight=None,
    verified_swe_only=False,
    no_swe=False,
    last_pass_backprop=False,
):
    reference_source, guidance_direction = resolve_guidance(student_model, reference_source, guidance_direction)
    size = resolve_round_size(student_model, problems_per_round)
    exclude_zero_of_eight = resolve_screen_filter(student_model, exclude_zero_of_eight)
    if no_swe and (student_model not in E4B_STUDENT_MODELS or size != 32 or verified_swe_only):
        raise ValueError("--no-swe requires a 32-problem E4B run without --verified-swe-only")
    if last_pass_backprop and student_model not in E4B_STUDENT_MODELS:
        raise ValueError("--last-pass-backprop is supported by the E4B run recipes")
    if student_model in E4B_STUDENT_MODELS:
        default_run, recipe = (E4B_DORY_RUN, E4B_DORY_RECIPE) if student_model == "e4b-dory" else (E4B_RUN, E4B_RECIPE)
        if size != DEFAULT_ROUND_SIZES[student_model]:
            default_run = default_run.with_name(f"{default_run.name}-16x8")
        if exclude_zero_of_eight:
            default_run = default_run.with_name(f"{default_run.name}-exclude-zero-of-eight")
        if verified_swe_only:
            default_run = default_run.with_name(f"{default_run.name}-verified-swe")
        if no_swe:
            default_run = default_run.with_name(f"{default_run.name}-no-swe")
            recipe += "-no-swe"
        if last_pass_backprop:
            default_run = default_run.with_name(f"{default_run.name}-last-pass")
            recipe += "-last-pass"
        return (run_dir or default_run).resolve(), recipe
    if verified_swe_only:
        raise ValueError("--verified-swe-only requires --student-model e4b or e4b-dory")
    if exclude_zero_of_eight:
        raise ValueError("--exclude-zero-of-eight requires --student-model e4b or e4b-dory")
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
    peak_lr = E4B_PEAK_LR if student_model in E4B_STUDENT_MODELS else PEAK_LR
    return {
        "lr": peak_lr * min(update / LR_WARMUP, 1.0),
        "lambda_plus": 0.5 * max(0, ANNEAL - update) / (ANNEAL - 1),
        "lambda_minus": 0.0,
    }


def verified_e4b_release():
    """Freeze current verified SWE membership while retaining the E4B non-SWE tasks."""
    from competition.gemma12b.mixed_rl.software_reward import is_ready  # noqa: PLC0415

    _, active = catalog()
    active_swe = {row["id"]: row for row in active if row["domain"] == "software"}
    key, source_rows = catalog(E4B_RELEASE)
    source = json.loads(release_path(key, ".manifest.json").read_bytes())
    retained = []
    for row in source_rows:
        if row["domain"] == "software":
            task = active_swe.get(row["id"])
            if task is None:
                continue
            if task["env"] != row["env"] or task["source"] != row["source"]:
                raise ValueError(f"SWE fixture differs from its E4B release: {row['id']}")
            if not is_ready(task):
                continue
        retained.append(row)
    if len(retained) == len(source_rows):
        materialize(key)
        return key
    levels = RouteLabels.load(source_rows, release=key).levels
    manifest = publish(
        retained,
        source["source_digests"],
        source["panels"],
        source["panel_sha256"],
        source["excluded_global_overlap"],
        levels={row["id"]: levels[row["id"]] for row in retained},
        activate=False,
        derivation={**source.get("derivation", {}), "verified_swe_source_release": key},
    )
    materialize(manifest["release"])
    return manifest["release"]


def swe_epoch_start(checkpoints, run_dir):
    """Recover SWE draws from completed round manifests, including pre-epoch runs."""
    used = set()
    for step in range(checkpoints.next_round - 1, -1, -1):
        path = run_dir / "rounds" / f"round-{step}" / "round.json"
        manifest = json.loads(path.read_bytes())
        if digest(canonical(manifest)) != checkpoints.records[step]["manifest_sha256"]:
            raise ValueError(f"Cannot recover the SWE epoch from a modified round: {path}")
        if state := manifest["routing"].get("swe_epoch"):
            return {"number": state["number"], "used_ids": sorted(used.union(state["used_ids"]))}
        used.update(group["id"] for group in manifest["groups"] if group["domain"] == "software")
    return {"number": 1, "used_ids": sorted(used)}


def draw_next(
    checkpoints,
    run_dir,
    *,
    student_model="12b",
    problems_per_round=None,
    exclude_zero_of_eight=None,
    verified_swe_only=None,
    no_swe=False,
):
    size = resolve_round_size(student_model, problems_per_round)
    limit = update_limit(student_model)
    if checkpoints.update >= limit:
        raise ValueError(f"The {limit}-update run is complete")
    folder = run_dir / "rounds" / f"round-{checkpoints.next_round}"
    path = folder / "round.json"
    previous = json.loads(path.read_bytes()) if path.exists() else None
    saved_path = path if previous is not None else folder.parent / f"round-{checkpoints.next_round - 1}/round.json"
    saved = previous
    if saved is None and checkpoints.next_round > 0 and saved_path.is_file():
        saved = json.loads(saved_path.read_bytes())
        step = checkpoints.next_round - 1
        if digest(canonical(saved)) != checkpoints.records[step]["manifest_sha256"]:
            raise ValueError(f"Cannot inherit settings from a modified round: {saved_path}")
    if saved is not None and (set(saved.get("domain_counts", {})) == set(NON_SWE_DOMAINS)) != no_swe:
        raise ValueError(f"The saved draw at {saved_path} uses a different domain set")
    saved_routing = saved["routing"] if saved is not None else {}
    previous_routing = saved_routing if previous is not None else None
    if exclude_zero_of_eight is None and saved is not None:
        exclude_zero_of_eight = saved_routing.get("exclude_zero_of_eight", False)
    exclude_zero_of_eight = resolve_screen_filter(student_model, exclude_zero_of_eight)
    if previous_routing is not None and exclude_zero_of_eight != previous_routing.get("exclude_zero_of_eight", False):
        raise ValueError(
            f"The saved draw at {path} uses a different exclusion setting. Resume with its original option."
        )
    saved_verified = "swe_epoch" in saved_routing
    if not saved_verified and saved is not None and student_model in E4B_STUDENT_MODELS:
        archived = json.loads(release_path(saved["release"], ".manifest.json").read_bytes())
        saved_verified = "verified_swe_source_release" in archived.get("derivation", {})
    if saved_verified and verified_swe_only is False:
        raise ValueError(f"The saved draw at {saved_path} requires --verified-swe-only.")
    if verified_swe_only is None:
        verified_swe_only = saved_verified
    if previous is not None:
        if verified_swe_only and not saved_verified:
            raise ValueError(f"The saved draw at {path} uses the full SWE pool. Resume with its original option.")
        release, tasks = catalog(previous["release"])
    else:
        default_release = E4B_RELEASE if student_model in E4B_STUDENT_MODELS else None
        release, tasks = catalog(verified_e4b_release() if verified_swe_only else default_release)
    each = (
        saved["each"]
        if saved is not None and (previous is not None or problems_per_round is None)
        else size // len(DOMAINS)
    )
    difficulty = routing_scores = None
    if student_model in E4B_STUDENT_MODELS and (previous_routing is None or "scores_sha256" in previous_routing):
        difficulty = RouteLabels.load(tasks, release=release)
        expected_sha256 = previous_routing["scores_sha256"] if previous_routing is not None else None
        routing_scores = RoutingScores.load(release, tasks, difficulty, expected_sha256=expected_sha256)
    epoch_options = {}
    if verified_swe_only and (previous_routing is None or "swe_epoch" in previous_routing):
        epoch_options["swe_epoch"] = swe_epoch_start(checkpoints, run_dir)
    manifest = draw(
        release,
        tasks,
        policy_revision(checkpoints.student),
        checkpoints.next_round,
        each=each,
        difficulty=difficulty,
        previous_routing=previous_routing,
        routing_scores=routing_scores,
        exclude_zero_of_eight=exclude_zero_of_eight,
        no_swe=no_swe,
        **epoch_options,
    )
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
    last_pass_backprop=False,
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
        "--weight-decay",
        str(E4B_WEIGHT_DECAY if student_model in E4B_STUDENT_MODELS else 0.0),
        "--strength",
        str(rates["lambda_plus"]),
        "--negative-scale",
        str(rates["lambda_minus"]),
        "--support-top-k",
        str(SUPPORT_TOP_K),
        "--require-full-sampling",
        "--last-pass-backprop" if last_pass_backprop else "--full-loop-backprop",
        "--parallel-students",
    ]


def evaluation_updates(update):
    return range(PERMANENT_UPDATE_INTERVAL, update + 1, PERMANENT_UPDATE_INTERVAL)


def milestone_eval_path(run_dir, update):
    return run_dir / f"eval-{update}-pass1-{EVAL_PANEL}-five"


def _evaluation_complete(output, checkpoint):
    if not (output / "summary.json").is_file():
        return False
    path = output / "plan.json"
    if not path.is_file():
        raise ValueError(f"Evaluation results at {output} require their original plan")
    plan = json.loads(path.read_bytes())
    checkpoints = {"candidate": str(checkpoint.resolve())}
    if plan.get("checkpoints") != checkpoints or plan.get("depths") != list(EVAL_DEPTHS):
        raise ValueError(f"Evaluation results at {output} belong to a different checkpoint or depth plan")
    if plan.get("panel") != EVAL_PANEL:
        raise ValueError(f"Evaluation results at {output} use a different panel")
    return True


def checkpoint_retention(run_dir, *, no_swe):
    if not no_swe:
        return {}

    def milestone_evaluated(update):
        checkpoint = run_dir / "checkpoints" / f"update-{update}"
        return _evaluation_complete(milestone_eval_path(run_dir, update), checkpoint)

    return {"recovery_interval": NO_SWE_RECOVERY_INTERVAL, "milestone_evaluated": milestone_evaluated}


def evaluate_milestone(run_dir, update, *, student_model="12b"):
    if update not in evaluation_updates(update_limit(student_model)):
        raise ValueError(f"Evaluation requires a permanent checkpoint every {PERMANENT_UPDATE_INTERVAL} updates")
    checkpoint = run_dir / "checkpoints" / f"update-{update}"
    output = milestone_eval_path(run_dir, update)
    if _evaluation_complete(output, checkpoint):
        return
    if not (checkpoint / "oprd_update.json").is_file():
        raise ValueError(f"Milestone evaluation requires the published update-{update} checkpoint")
    # Run evaluation after the updater releases its model contexts.
    subprocess.run(
        [
            str(TRAINING_RUNTIME / "bin/python"),
            str(ROOT / "competition/gemma12b/oprd_quick_eval.py"),
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(output),
            "--depths",
            *map(str, EVAL_DEPTHS),
            "--half-panel",
        ],
        cwd=ROOT,
        check=True,
    )
    if not _evaluation_complete(output, checkpoint):
        raise RuntimeError(f"Evaluation exited without a summary at {output}")


def evaluate_if_due(run_dir, update, *, student_model):
    for milestone in evaluation_updates(update):
        evaluate_milestone(run_dir, milestone, student_model=student_model)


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
    problems_per_round = resolve_round_size(student_model, getattr(args, "problems_per_round", None))
    exclude_zero_of_eight = getattr(args, "exclude_zero_of_eight", None)
    verified_swe_only = getattr(args, "verified_swe_only", None)
    no_swe = getattr(args, "no_swe", False)
    last_pass_backprop = getattr(args, "last_pass_backprop", False)
    run_dir, recipe = run_settings(
        args.run_dir,
        reference_source,
        guidance_direction,
        student_model=student_model,
        problems_per_round=problems_per_round,
        exclude_zero_of_eight=exclude_zero_of_eight,
        verified_swe_only=verified_swe_only,
        no_swe=no_swe,
        last_pass_backprop=last_pass_backprop,
    )
    limit = update_limit(student_model)
    if args.command == "plan":
        e4b = student_model in E4B_STUDENT_MODELS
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
                    "release": E4B_RELEASE if e4b else None,
                    "problems_per_round": problems_per_round,
                    "rollouts_per_problem": 8,
                    "routing_strategy": DORY_ROUTING if e4b else VERSION,
                    "exclude_zero_of_eight": resolve_screen_filter(student_model, exclude_zero_of_eight),
                    "verified_swe_only": bool(verified_swe_only),
                    "updates": limit,
                    "weight_decay": E4B_WEIGHT_DECAY if e4b else 0.0,
                    "rollout_sampling": {"thinking": True, "temperature": 1.0, "top_p": 1.0, "top_k": -1},
                    "eval_sampling": {"thinking": True, "temperature": 1.0, "top_p": 0.95, "top_k": 64},
                    "evaluation_updates": list(evaluation_updates(limit)),
                    "support_top_k": SUPPORT_TOP_K,
                    "loop_backprop_passes": int(last_pass_backprop),
                    **(
                        {
                            "domain_counts": dict.fromkeys(
                                NON_SWE_DOMAINS, problems_per_round // len(NON_SWE_DOMAINS)
                            ),
                            "depth_counts": e4b_depth_counts(problems_per_round),
                            "recovery_interval": NO_SWE_RECOVERY_INTERVAL,
                            "evaluation_panel": EVAL_PANEL,
                        }
                        if no_swe
                        else {}
                    ),
                    "milestones": {i: schedule(i, student_model=student_model) for i in (1, 5, 20, 44, 45, limit)},
                },
                indent=2,
            )
        )
        return
    with checkpoint_run(
        run_dir, student_checkpoint(student_model), recipe, **checkpoint_retention(run_dir, no_swe=no_swe)
    ) as checkpoints:
        if args.command == "draw":
            evaluate_if_due(run_dir, checkpoints.update, student_model=student_model)
            draw_next(
                checkpoints,
                run_dir,
                student_model=student_model,
                problems_per_round=problems_per_round,
                exclude_zero_of_eight=exclude_zero_of_eight,
                verified_swe_only=verified_swe_only,
                no_swe=no_swe,
            )
        elif args.command in ("evaluate20", "evaluate"):
            update = PERMANENT_UPDATE_INTERVAL if args.command == "evaluate20" else args.update
            if update > checkpoints.update:
                raise ValueError(f"Update {update} has no published checkpoint")
            evaluate_milestone(run_dir, update, student_model=student_model)
        else:
            folder = run_dir / "rounds" / f"round-{args.round_index}"
            manifest = json.loads((folder / "round.json").read_bytes())
            if manifest["step"] != args.round_index:
                raise ValueError("Round number differs from the stored draw")
            evaluate_if_due(run_dir, checkpoints.update, student_model=student_model)
            if args.round_index >= checkpoints.next_round and checkpoints.update >= limit:
                raise ValueError(f"The {limit}-update run is complete")
            if args.round_index == checkpoints.next_round:
                grade_path = folder / "graded.json"
                graded_bytes = grade_path.read_bytes()
                try:
                    ensure_grading_healthy(json.loads(graded_bytes))
                except GraderUnavailable as exc:
                    archived = folder / f"graded.outage-{digest(graded_bytes)}.json"
                    grade_path.replace(archived)
                    GradingDiagnostics(folder / "round.json", folder / "receipts.jsonl").record(
                        "grader_unavailable", step=args.round_index, error=str(exc), archived_grade=str(archived)
                    )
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
                        last_pass_backprop=last_pass_backprop,
                    ),
                    cwd=ROOT,
                    check=True,
                )
                checkpoints.finish_round()
            evaluate_if_due(run_dir, checkpoints.update, student_model=student_model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--student-model", choices=STUDENT_MODELS, default="12b")
    parser.add_argument("--problems-per-round", type=int, choices=ROUND_SIZES, help="E4B: 16 or 32 (default: 32)")
    parser.add_argument(
        "--exclude-zero-of-eight",
        action=argparse.BooleanOptionalAction,
        help="Use E4B's screened eligibility filter (enabled on new E4B runs by default)",
    )
    parser.add_argument(
        "--verified-swe-only", action="store_true", default=None, help="Refresh verified SWE before new E4B draws"
    )
    parser.add_argument("--no-swe", action="store_true", help="Draw equal quotas from the four non-SWE E4B domains")
    parser.add_argument("--last-pass-backprop", action="store_true", help="Train through the final core visit only")
    parser.add_argument("--reference-source", choices=REFERENCE_SOURCES)
    parser.add_argument("--guidance-direction", choices=GUIDANCE_DIRECTIONS)
    parser.add_argument("--prefix-reuse", choices=PREFIX_REUSE_MODES, default="all")
    parser.add_argument("--replay-offload", choices=REPLAY_OFFLOAD_MODES, default="adaptive")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "draw", "evaluate20"):
        commands.add_parser(name)
    commands.add_parser("evaluate").add_argument("update", type=int)
    commands.add_parser("update").add_argument("round_index", type=int)
    run(parser.parse_args())
