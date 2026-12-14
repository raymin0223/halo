"""Prepare and consume rounds for the cross-model Gemma OPRD experiments."""

# ruff: noqa: T201
import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from competition.gemma12b.agents.research import DEFAULT_TOOL_BUDGET
from competition.gemma12b.dev_dataset import APPWORLD_MAX_EPISODE_OUTPUT_TOKENS, SUPPORT_CUSTOMER_MAX_OUTPUT_TOKENS
from competition.gemma12b.dev_dataset import MANIFEST_SHA256 as DEV_PANEL_SHA256
from competition.gemma12b.dev_dataset import NAME as DEV_PANEL
from competition.gemma12b.dev_dataset import V3_NAME as DEV_V3_PANEL
from competition.gemma12b.dev_dataset import load as load_dev_dataset
from competition.gemma12b.mixed_rl import support_prompt
from competition.gemma12b.mixed_rl.grading_diagnostics import GradingDiagnostics
from competition.gemma12b.mixed_rl.oprd_checkpoints import PERMANENT_UPDATE_INTERVAL, checkpoint_run
from competition.gemma12b.mixed_rl.oprd_replay import MIN_GRADED_ROLLOUTS, policy_revision
from competition.gemma12b.mixed_rl.pool import (
    AGENT_DOMAINS,
    BASE,
    DOMAINS,
    NON_SWE_DOMAINS,
    ROOT,
    actor_rows,
    atomic,
    canonical,
    catalog,
    digest,
    domain_quotas,
    draw,
    no_swe_domains,
    publish,
    release_path,
)
from competition.gemma12b.mixed_rl.routing import (
    DEPTH_DIFFICULTY_ROUTING,
    DORY_ROUTING,
    FIXED_DEPTH_ROUTING,
    RANDOM_DEPTH_ROUTING,
    VERSION,
    RouteLabels,
    e4b_depth_counts,
)
from competition.gemma12b.mixed_rl.routing_scores import RoutingScores, materialize

MODELS = ROOT / "private_record/models"
TRAINING_RUNTIME = ROOT / "private_record/.venv-b200"
STUDENT = MODELS / "looped-gemma-4-12B-it-split-qkv"
E4B_STUDENT = MODELS / "looped-gemma-4-E4B-it"
E4B_DORY_STUDENT = MODELS / "dory-gemma-4-E4B-it"
E4B_INKLING_FULL_MODEL = "e4b-inkling-full"
E4B_INKLING_ARCH_V2_MODEL = "e4b-inkling-arch-v2"
E4B_INKLING_ARCH_V3_MODEL = "e4b-inkling-arch-v3"
E4B_INKLING_ARCH_V4_MODEL = "e4b-inkling-arch-v4"
E4B_INKLING_ARCH_V5_MODEL = "e4b-inkling-arch-v5"
E4B_INKLING_ARCH_V6_MODEL = "e4b-inkling-arch-v6"
E4B_TWO_PASS_MODELS = (
    E4B_INKLING_ARCH_V2_MODEL,
    E4B_INKLING_ARCH_V3_MODEL,
    E4B_INKLING_ARCH_V4_MODEL,
    E4B_INKLING_ARCH_V5_MODEL,
    E4B_INKLING_ARCH_V6_MODEL,
)
E4B_STUDENT_MODELS = ("e4b", "e4b-dory", E4B_INKLING_FULL_MODEL, *E4B_TWO_PASS_MODELS)
STOCK_E4B_MODEL = "e4b-stock"
STOCK_E4B_OPD_MODEL = "e4b-stock-opd"
STOCK_E4B_OPRD_MODEL = "e4b-stock-oprd"
STOCK_E4B_MODELS = (STOCK_E4B_MODEL, STOCK_E4B_OPD_MODEL, STOCK_E4B_OPRD_MODEL)
E4B_INKLING_GRPO_MODEL = "e4b-inkling-grpo"
PURE_GRPO_MODELS = (STOCK_E4B_MODEL, E4B_INKLING_GRPO_MODEL)
E4B_20_UPDATE_MODELS = (*PURE_GRPO_MODELS, STOCK_E4B_OPD_MODEL)
HALO_UPDATE_MODELS = (*E4B_20_UPDATE_MODELS, STOCK_E4B_OPRD_MODEL)
E4B_MODELS = (*E4B_STUDENT_MODELS, *E4B_20_UPDATE_MODELS, STOCK_E4B_OPRD_MODEL)
STUDENT_MODELS = ("12b", *E4B_MODELS)
TEACHER = MODELS / "gemma-4-31B-it"
REFERENCE = MODELS / "gemma-4-12B-it"
RUN = BASE / "inkling-oprd100-split-qkv"
E4B_RUN = BASE / "inkling-e4b-oprd100"
E4B_DORY_RUN = BASE / "dory-e4b-oprd100"
E4B_INKLING_FULL_RUN = BASE / "inkling-full-e4b-oprd10"
# Saved checkpoints use this recipe ID to validate ownership on resume.
E4B_RECIPE = "inkling-e4b-oprd75-31bit-reverse-kl-v1"
E4B_DORY_RECIPE = "dory-e4b-oprd100-31bit-reverse-kl-v1"
E4B_INKLING_FULL_RECIPE = "inkling-e4b-oprd10-31bit-reverse-kl-full"
E4B_RELEASE = "ebca7e82239b26ff2f4fb60e20465429fdd3cc0ef663fbe7df894d44633623df"
E4B_NO_SWE_RELEASE = "2c54e317e57c5d0c293fc1b300e11853085b1367e8bcfd72f51b35ec66aecbe4"
RECIPE = "inkling-oprd100-split-qkv-31bit-minus-12bit-v1"
STUDENT_REFERENCE_RECIPE = "inkling-oprd100-split-qkv-31bit-minus-student-v1"
REVERSE_KL_RECIPE = "inkling-oprd100-split-qkv-31bit-reverse-kl-v1"
REFERENCE_SOURCES = ("checkpoint", "student")
GUIDANCE_DIRECTIONS = ("logit-delta", "reverse-kl")
PREFIX_REUSE_MODES = ("all", "nested", "frozen", "off")
REPLAY_OFFLOAD_MODES = ("adaptive", "host")
UPDATES = 100
E4B_UPDATES = 100
E4B_INKLING_FULL_UPDATES = 10
DEFAULT_ROUND_SIZES = {"12b": 16, **dict.fromkeys(E4B_MODELS, 32)}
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
    return {
        "12b": STUDENT,
        "e4b": E4B_STUDENT,
        STOCK_E4B_MODEL: MODELS / "gemma-4-E4B-it",
        STOCK_E4B_OPD_MODEL: MODELS / "gemma-4-E4B-it",
        STOCK_E4B_OPRD_MODEL: MODELS / "gemma-4-E4B-it",
        "e4b-dory": E4B_DORY_STUDENT,
        E4B_INKLING_FULL_MODEL: E4B_STUDENT,
        E4B_INKLING_ARCH_V2_MODEL: MODELS / "looped-gemma-4-E4B-it-arch-v2",
        E4B_INKLING_ARCH_V3_MODEL: MODELS / "looped-gemma-4-E4B-it-arch-v3",
        E4B_INKLING_ARCH_V4_MODEL: MODELS / "looped-gemma-4-E4B-it-arch-v4",
        E4B_INKLING_ARCH_V5_MODEL: MODELS / "looped-gemma-4-E4B-it-arch-v5",
        E4B_INKLING_ARCH_V6_MODEL: MODELS / "looped-gemma-4-E4B-it-arch-v6",
        E4B_INKLING_GRPO_MODEL: E4B_STUDENT,
    }[student_model]


def update_limit(student_model):
    if student_model in E4B_20_UPDATE_MODELS:
        return 20
    if student_model == E4B_INKLING_FULL_MODEL:
        return E4B_INKLING_FULL_UPDATES
    return {
        "12b": UPDATES,
        "e4b": E4B_UPDATES,
        "e4b-dory": E4B_UPDATES,
        **dict.fromkeys(E4B_TWO_PASS_MODELS, E4B_UPDATES),
        STOCK_E4B_OPRD_MODEL: E4B_UPDATES,
    }[student_model]


def resolve_guidance(student_model, reference_source=None, guidance_direction=None):
    if student_model not in STUDENT_MODELS:
        raise ValueError(f"Unknown student model: {student_model}")
    e4b = student_model in E4B_MODELS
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


def resolve_update_trainer(student_model, update_trainer):
    return "halo" if student_model in HALO_UPDATE_MODELS else update_trainer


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
    return student_model in E4B_MODELS if exclude_zero_of_eight is None else exclude_zero_of_eight


def resolve_no_swe_release(no_swe, release):
    if release is not None:
        if not no_swe:
            raise ValueError("--no-swe-release requires --no-swe")
        release_path(release)
    return release or E4B_NO_SWE_RELEASE


def resolve_depth_counts(size, depth_counts):
    if depth_counts is None:
        return e4b_depth_counts(size)
    if len(depth_counts) != 3 or any(type(count) is not int or count < 0 for count in depth_counts):
        raise ValueError("--depth-counts requires three nonnegative integers")
    if sum(depth_counts) != size:
        raise ValueError(f"--depth-counts must sum to {size} problems per round")
    return dict(zip(("1", "2", "3"), depth_counts, strict=True))


def model_depth_counts(student_model, size, depth_counts):
    if student_model not in E4B_TWO_PASS_MODELS:
        return depth_counts
    if depth_counts is None:
        return (0, size, 0)
    if resolve_depth_counts(size, depth_counts)["3"]:
        raise ValueError(f"{student_model} supports only one- and two-pass rollouts")
    return depth_counts


def resolve_lr_warmup(student_model, lr_warmup_updates):
    if lr_warmup_updates is None:
        return 0 if student_model == E4B_INKLING_FULL_MODEL else LR_WARMUP
    if type(lr_warmup_updates) is not int or lr_warmup_updates < 0:
        raise ValueError("--lr-warmup-updates must be a nonnegative integer")
    return lr_warmup_updates


def resolve_oprd_anneal_updates(oprd_anneal_updates):
    if oprd_anneal_updates is None:
        return ANNEAL
    if type(oprd_anneal_updates) is not int or oprd_anneal_updates < 2:
        raise ValueError("--oprd-anneal-updates must be an integer of at least 2")
    return oprd_anneal_updates


def _tasksync_start_round(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("TaskSync filter start must be a nonnegative round number")
    return number


def add_run_overrides(parser):
    parser.add_argument(
        "--tasksync-min-one-from-round",
        type=_tasksync_start_round,
        metavar="N",
        help="With --exclude-zero-of-eight, require a TaskSync screen sum of at least one "
        "from round N (one-based, 0 keeps the original filter)",
    )
    parser.add_argument(
        "--depth-counts",
        type=int,
        nargs=3,
        metavar=("PASS1", "PASS2", "PASS3"),
        help="E4B problem counts at depths 1, 2, and 3",
    )
    routing = parser.add_mutually_exclusive_group()
    routing.add_argument(
        "--random-depth-routing",
        action="store_true",
        help="Assign drawn groups to the requested depths using the round seed",
    )
    routing.add_argument(
        "--depth-difficulty-weight",
        type=float,
        choices=sorted(DEPTH_DIFFICULTY_ROUTING),
        help="Weight of the difficulty quantile alongside the fixed 0.7 weight on seeded noise",
    )
    parser.add_argument("--lr-warmup-updates", type=int, help="E4B optimizer updates to reach peak learning rate")
    parser.add_argument("--oprd-anneal-updates", type=int, help="E4B optimizer update when OPRD guidance reaches zero")
    parser.add_argument(
        "--evaluation-panel",
        choices=("half", "full", DEV_PANEL, DEV_V3_PANEL),
        default=EVAL_PANEL,
        help="Development panel for milestone evaluation",
    )
    parser.add_argument(
        "--skip-intermediate-evals",
        action="store_true",
        help="Run automatic evaluation only at the final optimizer update",
    )
    parser.add_argument("--archive-model-every", type=int, help="Keep model weights at this update interval")
    parser.add_argument(
        "--latest-optimizer-only",
        action="store_true",
        help="Keep only the latest full checkpoint and any configured model-weight archives",
    )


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
    no_swe_release=None,
    depth_counts=None,
    random_depth_routing=False,
    depth_difficulty_weight=None,
    lr_warmup_updates=None,
    oprd_anneal_updates=None,
):
    reference_source, guidance_direction = resolve_guidance(student_model, reference_source, guidance_direction)
    size = resolve_round_size(student_model, problems_per_round)
    depth_counts = model_depth_counts(student_model, size, depth_counts)
    exclude_zero_of_eight = resolve_screen_filter(student_model, exclude_zero_of_eight)
    release = resolve_no_swe_release(no_swe, no_swe_release)
    if no_swe and (student_model not in E4B_MODELS or size != 32 or verified_swe_only):
        raise ValueError("--no-swe requires a 32-problem E4B run without --verified-swe-only")
    if student_model in STOCK_E4B_MODELS and (
        not no_swe or tuple(depth_counts or ()) != (32, 0, 0) or last_pass_backprop
    ):
        raise ValueError("Stock E4B requires --no-swe --depth-counts 32 0 0")
    if student_model in (STOCK_E4B_MODEL, STOCK_E4B_OPD_MODEL) and oprd_anneal_updates is not None:
        raise ValueError("Stock E4B GRPO and OPD have no OPRD schedule")
    if student_model == E4B_INKLING_GRPO_MODEL and (
        not no_swe or tuple(depth_counts or ()) != (0, 0, 32) or last_pass_backprop or oprd_anneal_updates is not None
    ):
        raise ValueError("Inkling E4B GRPO requires --no-swe --depth-counts 0 0 32 and full-loop backpropagation")
    if last_pass_backprop and student_model not in E4B_STUDENT_MODELS:
        raise ValueError("--last-pass-backprop is supported by the E4B run recipes")
    if last_pass_backprop and student_model in (E4B_INKLING_FULL_MODEL, E4B_INKLING_ARCH_V6_MODEL):
        raise ValueError("The Inkling full-loop recipe requires backpropagation through every pass.")
    if student_model not in E4B_MODELS and (depth_counts is not None or lr_warmup_updates is not None):
        raise ValueError("--depth-counts and --lr-warmup-updates require an E4B model")
    if random_depth_routing:
        counts = resolve_depth_counts(size, depth_counts)
        if depth_counts is None or sum(count > 0 for count in counts.values()) < 2:
            raise ValueError("--random-depth-routing requires --depth-counts with at least two occupied depths")
    if depth_difficulty_weight is not None:
        if depth_difficulty_weight not in DEPTH_DIFFICULTY_ROUTING:
            raise ValueError("Unsupported --depth-difficulty-weight")
        if (
            random_depth_routing
            or student_model not in E4B_MODELS
            or depth_counts is None
            or sum(count > 0 for count in resolve_depth_counts(size, depth_counts).values()) < 2
        ):
            raise ValueError("--depth-difficulty-weight requires E4B with mixed --depth-counts and difficulty routing")
    if student_model not in E4B_MODELS and oprd_anneal_updates is not None:
        raise ValueError("--oprd-anneal-updates requires an E4B model")
    if student_model in E4B_MODELS:
        default_run, recipe = {
            "e4b": (E4B_RUN, E4B_RECIPE),
            E4B_INKLING_ARCH_V2_MODEL: (BASE / "inkling-e4b-arch-v2-oprd100", f"{E4B_RECIPE}-arch-v2"),
            E4B_INKLING_ARCH_V3_MODEL: (BASE / "inkling-e4b-arch-v3-oprd100", f"{E4B_RECIPE}-arch-v3"),
            E4B_INKLING_ARCH_V4_MODEL: (BASE / "inkling-e4b-arch-v4-oprd100", f"{E4B_RECIPE}-arch-v4"),
            E4B_INKLING_ARCH_V5_MODEL: (BASE / "inkling-e4b-arch-v5-oprd100", f"{E4B_RECIPE}-arch-v5"),
            E4B_INKLING_ARCH_V6_MODEL: (BASE / "inkling-e4b-arch-v6-oprd100", f"{E4B_RECIPE}-arch-v6"),
            STOCK_E4B_MODEL: (BASE / "stock-e4b-halo-grpo20", "stock-e4b-halo-grpo20"),
            STOCK_E4B_OPD_MODEL: (BASE / "stock-e4b-halo-opd20", "stock-e4b-halo-opd20"),
            STOCK_E4B_OPRD_MODEL: (BASE / "stock-e4b-halo-oprd100", "stock-e4b-halo-oprd100"),
            "e4b-dory": (E4B_DORY_RUN, E4B_DORY_RECIPE),
            E4B_INKLING_FULL_MODEL: (E4B_INKLING_FULL_RUN, E4B_INKLING_FULL_RECIPE),
            E4B_INKLING_GRPO_MODEL: (BASE / "inkling-e4b-halo-grpo20", "inkling-e4b-halo-grpo20"),
        }[student_model]
        if student_model == E4B_INKLING_ARCH_V3_MODEL:
            config_path = student_checkpoint(student_model) / "config.json"
            if config_path.is_file() and json.loads(config_path.read_bytes()).get("inkling_pass_specific_ple") is True:
                default_run = BASE / "inkling-e4b-arch-v3-ple-oprd100"
                recipe = f"{E4B_RECIPE}-arch-v3-ple"
        if size != DEFAULT_ROUND_SIZES[student_model]:
            default_run = default_run.with_name(f"{default_run.name}-16x8")
        if exclude_zero_of_eight:
            default_run = default_run.with_name(f"{default_run.name}-exclude-zero-of-eight")
        if verified_swe_only:
            default_run = default_run.with_name(f"{default_run.name}-verified-swe")
        if no_swe:
            default_run = default_run.with_name(f"{default_run.name}-no-swe-{release[:8]}")
            recipe += "-no-swe"
        if last_pass_backprop:
            default_run = default_run.with_name(f"{default_run.name}-last-pass")
            recipe += "-last-pass"
        if depth_counts is not None:
            counts = resolve_depth_counts(size, depth_counts)
            suffix = "-depth-" + "-".join(str(count) for count in counts.values())
            default_run = default_run.with_name(default_run.name + suffix)
            recipe += suffix
        routing_override = (
            RANDOM_DEPTH_ROUTING if random_depth_routing else DEPTH_DIFFICULTY_ROUTING.get(depth_difficulty_weight)
        )
        if routing_override not in (None, DORY_ROUTING):
            suffix = f"-{routing_override}"
            default_run = default_run.with_name(default_run.name + suffix)
            recipe += suffix
        if lr_warmup_updates is not None:
            suffix = f"-warmup-{resolve_lr_warmup(student_model, lr_warmup_updates)}"
            default_run = default_run.with_name(default_run.name + suffix)
            recipe += suffix
        if oprd_anneal_updates is not None:
            suffix = f"-anneal-{resolve_oprd_anneal_updates(oprd_anneal_updates)}"
            default_run = default_run.with_name(default_run.name + suffix)
            recipe += suffix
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


def schedule(update, *, student_model="12b", lr_warmup_updates=None, oprd_anneal_updates=None):
    """One-based optimizer update. Empty rollout rounds do not advance either schedule."""
    limit = update_limit(student_model)
    if type(update) is not int or not 1 <= update <= limit:
        raise ValueError(f"Expected an optimizer update from 1 through {limit}")
    peak_lr = E4B_PEAK_LR if student_model in E4B_MODELS else PEAK_LR
    warmup = resolve_lr_warmup(student_model, lr_warmup_updates)
    anneal = resolve_oprd_anneal_updates(oprd_anneal_updates)
    lr = peak_lr if warmup == 0 else peak_lr * min(update / warmup, 1.0)
    return {
        "lr": lr,
        "lambda_plus": 0.0 if student_model in E4B_20_UPDATE_MODELS else 0.5 * max(0, anneal - update) / (anneal - 1),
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
    tasksync_min_one_from_round=None,
    verified_swe_only=None,
    no_swe=False,
    no_swe_release=None,
    depth_counts=None,
    random_depth_routing=False,
    depth_difficulty_weight=None,
    support_role_guidance=None,
):
    size = resolve_round_size(student_model, problems_per_round)
    depth_counts = model_depth_counts(student_model, size, depth_counts)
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
    if saved is not None:
        saved_domains = set(saved.get("domain_counts", {}))
        saved_no_swe = saved_domains in (set(AGENT_DOMAINS), set(NON_SWE_DOMAINS))
        if saved_no_swe != no_swe:
            raise ValueError(f"The saved draw at {saved_path} uses a different domain set")
    chosen_no_swe_release = resolve_no_swe_release(no_swe, no_swe_release)
    if saved is not None and no_swe_release is not None and saved["release"] != chosen_no_swe_release:
        raise ValueError(f"The saved draw at {saved_path} uses a different no-SWE release")
    saved_routing = saved["routing"] if saved is not None else {}
    previous_routing = saved_routing if previous is not None else None
    if saved is not None and (saved_routing.get("strategy") == RANDOM_DEPTH_ROUTING) != random_depth_routing:
        raise ValueError(f"The saved draw at {saved_path} uses a different depth routing strategy")
    saved_strategy = saved_routing.get("strategy")
    difficulty_strategy = DEPTH_DIFFICULTY_ROUTING.get(depth_difficulty_weight, DORY_ROUTING)
    if (
        saved is not None
        and (depth_difficulty_weight is not None or saved_strategy == DEPTH_DIFFICULTY_ROUTING[0.2])
        and saved_strategy != difficulty_strategy
    ):
        raise ValueError(f"The saved draw at {saved_path} uses a different difficulty routing weight")
    if depth_counts is not None:
        depth_counts = resolve_depth_counts(size, depth_counts)
        if saved is not None and saved_routing.get("depth_counts") != depth_counts:
            raise ValueError(f"The saved draw at {saved_path} uses different depth counts")
    if exclude_zero_of_eight is None and saved is not None:
        exclude_zero_of_eight = saved_routing.get("exclude_zero_of_eight", False)
    exclude_zero_of_eight = resolve_screen_filter(student_model, exclude_zero_of_eight)
    if previous_routing is not None and exclude_zero_of_eight != previous_routing.get("exclude_zero_of_eight", False):
        raise ValueError(
            f"The saved draw at {path} uses a different exclusion setting. Resume with its original option."
        )
    saved_verified = "swe_epoch" in saved_routing
    if not saved_verified and saved is not None and student_model in E4B_MODELS:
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
        default_release = E4B_RELEASE if student_model in E4B_MODELS else None
        if no_swe:
            default_release = saved["release"] if saved is not None else chosen_no_swe_release
        release, tasks = catalog(verified_e4b_release() if verified_swe_only else default_release)
    each = (
        saved["each"]
        if saved is not None and (previous is not None or problems_per_round is None)
        else size // len(DOMAINS)
    )
    difficulty = routing_scores = None
    if student_model in E4B_MODELS and (previous_routing is None or "scores_sha256" in previous_routing):
        difficulty = RouteLabels.load(tasks, release=release)
        expected_sha256 = previous_routing["scores_sha256"] if previous_routing is not None else None
        routing_scores = RoutingScores.load(release, tasks, difficulty, expected_sha256=expected_sha256)
    draw_options = {}
    # A saved draw owns its filter, including legacy draws without a threshold.
    if previous is not None or (tasksync_min_one_from_round is None and saved is not None):
        tasksync_min_one_from_round = saved.get("tasksync_min_one_from_round")
    if tasksync_min_one_from_round:
        draw_options["tasksync_min_one_from_round"] = tasksync_min_one_from_round
    if verified_swe_only and (previous_routing is None or "swe_epoch" in previous_routing):
        draw_options["swe_epoch"] = swe_epoch_start(checkpoints, run_dir)
    if depth_counts is not None:
        draw_options["depth_counts"] = depth_counts
    if random_depth_routing:
        draw_options["random_depth_routing"] = True
    if depth_difficulty_weight is not None:
        draw_options["depth_difficulty_weight"] = depth_difficulty_weight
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
        **draw_options,
    )
    if previous is None:
        guidance = support_role_guidance if support_role_guidance is not None else dict.fromkeys(
            support_prompt.SUPPORT_DOMAINS, support_prompt.SUPPORT_ROLE_GUIDANCE_VERSION
        )
    else:
        guidance = previous.get("support_role_guidance")
    if guidance is not None:
        manifest["support_role_guidance"] = guidance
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
    lr_warmup_updates=None,
    oprd_anneal_updates=None,
    update_trainer="legacy",
    shared_replay="off",
):
    if shared_replay != "off" and student_model != E4B_INKLING_ARCH_V6_MODEL:
        raise ValueError("Shared replay is only available for the v6 agent recipe")
    reference_source, guidance_direction = resolve_guidance(student_model, reference_source, guidance_direction)
    update_trainer = resolve_update_trainer(student_model, update_trainer)
    rates = schedule(
        update, student_model=student_model, lr_warmup_updates=lr_warmup_updates, oprd_anneal_updates=oprd_anneal_updates
    )
    stock = student_model in STOCK_E4B_MODELS
    pure_grpo = student_model in PURE_GRPO_MODELS
    needs_teacher = not pure_grpo and (student_model != STOCK_E4B_OPRD_MODEL or rates["lambda_plus"] > 0.0)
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
        *(["--teacher", str(TEACHER)] if needs_teacher else []),
        *(["--token-opd", "--parallel-opd-teacher"] if student_model == STOCK_E4B_OPD_MODEL else []),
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
        str(E4B_WEIGHT_DECAY if student_model in E4B_MODELS else 0.0),
        "--strength",
        str(rates["lambda_plus"]),
        "--negative-scale",
        str(rates["lambda_minus"]),
        "--support-top-k",
        str(SUPPORT_TOP_K),
        "--require-full-sampling",
        *([] if stock else ["--last-pass-backprop" if last_pass_backprop else "--full-loop-backprop"]),
        "--parallel-students",
        *(["--shared-replay", shared_replay] if shared_replay != "off" else []),
        *(["--update-trainer", "halo"] if update_trainer == "halo" else []),
    ]


def evaluation_updates(update, *, student_model="12b", skip_intermediate_evals=False):
    if skip_intermediate_evals:
        final = update_limit(student_model)
        return range(final, min(update, final) + 1)
    interval = E4B_INKLING_FULL_UPDATES if student_model == E4B_INKLING_FULL_MODEL else PERMANENT_UPDATE_INTERVAL
    return range(interval, update + 1, interval)


def evaluation_depths_for_run(depth_counts, *, student_model):
    if depth_counts is None:
        return EVAL_DEPTHS
    active = tuple(depth for depth, count in zip(EVAL_DEPTHS, depth_counts, strict=True) if count)
    return active if len(active) == 1 or student_model in E4B_TWO_PASS_MODELS else EVAL_DEPTHS


def milestone_eval_path(
    run_dir, update, *, evaluation_panel=EVAL_PANEL, evaluation_depths=EVAL_DEPTHS, legacy_support=False
):
    suffix = "" if evaluation_depths == EVAL_DEPTHS else "".join(f"-p{depth}" for depth in evaluation_depths)
    if evaluation_panel in (DEV_PANEL, DEV_V3_PANEL) and not legacy_support:
        suffix += f"-support-{support_prompt.SUPPORT_ROLE_GUIDANCE_VERSION}"
    scope = "three" if evaluation_panel == DEV_V3_PANEL else "five"
    return run_dir / f"eval-{update}-pass1-{evaluation_panel}-{scope}{suffix}"


def _evaluation_complete(
    output, checkpoint, *, evaluation_panel=EVAL_PANEL, evaluation_depths=EVAL_DEPTHS, legacy_support=False
):
    if not (output / "summary.json").is_file():
        return False
    path = output / "plan.json"
    if not path.is_file():
        raise ValueError(f"Evaluation results at {output} require their original plan")
    plan = json.loads(path.read_bytes())
    checkpoints = {"candidate": str(checkpoint.resolve())}
    if plan.get("checkpoints") != checkpoints or plan.get("depths") != list(evaluation_depths):
        raise ValueError(f"Evaluation results at {output} belong to a different checkpoint or depth plan")
    if plan.get("panel") != evaluation_panel:
        raise ValueError(f"Evaluation results at {output} use a different panel")
    if plan.get("research_tool_budget", DEFAULT_TOOL_BUDGET) != DEFAULT_TOOL_BUDGET:
        raise ValueError(f"Evaluation results at {output} use a diagnostic Research tool budget")
    if evaluation_panel in (DEV_PANEL, DEV_V3_PANEL):
        expected_sha256 = DEV_PANEL_SHA256
        if evaluation_panel == DEV_V3_PANEL:
            dataset, expected_sha256 = load_dev_dataset(panel=DEV_V3_PANEL)
            task_ids = {domain: [row["id"] for row in rows] for domain, rows in dataset["rows"].items()}
            if plan.get("task_ids") != task_ids:
                raise ValueError(f"Evaluation results at {output} use different {DEV_V3_PANEL} task IDs")
        if plan.get("dev_dataset_sha256") != expected_sha256:
            raise ValueError(f"Evaluation results at {output} use a different {evaluation_panel} dataset")
        if plan.get("appworld_max_episode_output_tokens") != APPWORLD_MAX_EPISODE_OUTPUT_TOKENS:
            raise ValueError(f"Evaluation results at {output} use a different AppWorld output budget")
        if plan.get("support_customer_max_output_tokens") != SUPPORT_CUSTOMER_MAX_OUTPUT_TOKENS:
            raise ValueError(f"Evaluation results at {output} use a different τ² customer output budget")
        expected_prompt = None if legacy_support else support_prompt.guidance_identity()
        summary = json.loads((output / "summary.json").read_bytes())
        if plan.get("support_agent_prompt") != expected_prompt or summary.get("support_agent_prompt") != expected_prompt:
            raise ValueError(f"Evaluation results at {output} use a different τ² agent prompt")
    return True


def _historical_dev_evaluation_complete(run_dir, update, checkpoint, *, evaluation_panel, evaluation_depths):
    if evaluation_panel != DEV_PANEL:
        return False
    options = {"evaluation_panel": evaluation_panel, "evaluation_depths": evaluation_depths, "legacy_support": True}
    output = milestone_eval_path(run_dir, update, **options)
    return _evaluation_complete(output, checkpoint, **options)


def checkpoint_retention(run_dir, *, no_swe, evaluation_panel=EVAL_PANEL, evaluation_depths=EVAL_DEPTHS):
    if not no_swe:
        return {}

    def milestone_evaluated(update):
        checkpoint = run_dir / "checkpoints" / f"update-{update}"
        options = {"evaluation_panel": evaluation_panel, "evaluation_depths": evaluation_depths}
        output = milestone_eval_path(run_dir, update, **options)
        return _evaluation_complete(output, checkpoint, **options) or _historical_dev_evaluation_complete(
            run_dir, update, checkpoint, **options
        )

    return {"recovery_interval": NO_SWE_RECOVERY_INTERVAL, "milestone_evaluated": milestone_evaluated}


def evaluate_milestone(run_dir, update, *, student_model="12b", evaluation_panel=EVAL_PANEL, evaluation_depths=EVAL_DEPTHS):
    if update not in evaluation_updates(update_limit(student_model), student_model=student_model):
        raise ValueError(f"Update {update} is not an evaluation milestone for {student_model}")
    checkpoint = run_dir / "checkpoints" / f"update-{update}"
    options = {"evaluation_panel": evaluation_panel, "evaluation_depths": evaluation_depths}
    output = milestone_eval_path(run_dir, update, **options)
    if _evaluation_complete(output, checkpoint, **options):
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
            *map(str, evaluation_depths),
            f"--{evaluation_panel}-panel",
        ],
        cwd=ROOT,
        check=True,
    )
    if not _evaluation_complete(output, checkpoint, **options):
        raise RuntimeError(f"Evaluation exited without a summary at {output}")


def evaluate_if_due(
    run_dir,
    update,
    *,
    student_model,
    evaluation_panel=EVAL_PANEL,
    evaluation_depths=EVAL_DEPTHS,
    skip_intermediate_evals=False,
):
    options = {"evaluation_panel": evaluation_panel, "evaluation_depths": evaluation_depths}
    for milestone in evaluation_updates(
        update, student_model=student_model, skip_intermediate_evals=skip_intermediate_evals
    ):
        checkpoint = run_dir / "checkpoints" / f"update-{milestone}"
        output = milestone_eval_path(run_dir, milestone, **options)
        if not (output / "summary.json").exists() and _historical_dev_evaluation_complete(
            run_dir, milestone, checkpoint, **options
        ):
            continue
        evaluate_milestone(run_dir, milestone, student_model=student_model, **options)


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
        if any("error" not in outcome for group in groups for outcome in group["outcomes"]):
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
    update_trainer = resolve_update_trainer(student_model, getattr(args, "update_trainer", "legacy"))
    problems_per_round = resolve_round_size(student_model, getattr(args, "problems_per_round", None))
    exclude_zero_of_eight = getattr(args, "exclude_zero_of_eight", None)
    tasksync_min_one_from_round = getattr(args, "tasksync_min_one_from_round", None)
    verified_swe_only = getattr(args, "verified_swe_only", None)
    no_swe = getattr(args, "no_swe", False)
    no_swe_release = getattr(args, "no_swe_release", None)
    last_pass_backprop = getattr(args, "last_pass_backprop", False)
    depth_counts = model_depth_counts(student_model, problems_per_round, getattr(args, "depth_counts", None))
    random_depth_routing = getattr(args, "random_depth_routing", False)
    depth_difficulty_weight = getattr(args, "depth_difficulty_weight", None)
    lr_warmup_updates = getattr(args, "lr_warmup_updates", None)
    oprd_anneal_updates = getattr(args, "oprd_anneal_updates", None)
    evaluation_panel = getattr(args, "evaluation_panel", EVAL_PANEL)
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
        no_swe_release=no_swe_release,
        depth_counts=depth_counts,
        random_depth_routing=random_depth_routing,
        depth_difficulty_weight=depth_difficulty_weight,
        lr_warmup_updates=lr_warmup_updates,
        oprd_anneal_updates=oprd_anneal_updates,
    )
    limit = update_limit(student_model)
    evaluation_depths = evaluation_depths_for_run(depth_counts, student_model=student_model)
    evaluation = {"evaluation_panel": evaluation_panel, "evaluation_depths": evaluation_depths}
    archive_model_every = getattr(args, "archive_model_every", None)
    latest_optimizer_only = getattr(args, "latest_optimizer_only", False)
    schedule_options = {
        "student_model": student_model,
        "skip_intermediate_evals": getattr(args, "skip_intermediate_evals", False),
    }
    if args.command == "plan":
        until = getattr(args, "until_update", None)
        if until is not None and not 1 <= until <= limit:
            raise ValueError(f"--until-update must be between 1 and {limit}")
        stock = student_model in STOCK_E4B_MODELS
        token_opd = student_model == STOCK_E4B_OPD_MODEL
        pure_grpo = student_model in PURE_GRPO_MODELS
        no_oprd = student_model in E4B_20_UPDATE_MODELS
        e4b = student_model in E4B_MODELS
        warmup = resolve_lr_warmup(student_model, lr_warmup_updates)
        anneal = resolve_oprd_anneal_updates(oprd_anneal_updates)
        release = resolve_no_swe_release(no_swe, no_swe_release) if no_swe else E4B_RELEASE
        no_swe_plan = {}
        if no_swe:
            domains = NON_SWE_DOMAINS
            if no_swe_release is not None:
                catalog_manifest = json.loads(release_path(release, ".manifest.json").read_bytes())
                domains = no_swe_domains(catalog_manifest["domains"])
                if version := catalog_manifest.get("derivation", {}).get("dataset_version"):
                    no_swe_plan["training_dataset_version"] = version
            no_swe_plan["domain_counts"] = domain_quotas(domains, problems_per_round, step=0)
        routing_strategy = DORY_ROUTING if e4b else VERSION
        if random_depth_routing:
            routing_strategy = RANDOM_DEPTH_ROUTING
        elif len(evaluation_depths) == 1:
            routing_strategy = FIXED_DEPTH_ROUTING
        elif depth_difficulty_weight is not None:
            routing_strategy = DEPTH_DIFFICULTY_ROUTING[depth_difficulty_weight]
        print(
            json.dumps(
                {
                    "student": str(student_checkpoint(student_model)),
                    "teacher": None if pure_grpo else str(TEACHER),
                    "reference_source": None if no_oprd else reference_source,
                    "guidance_direction": None if no_oprd else guidance_direction,
                    "prefix_reuse": prefix_reuse,
                    "replay_offload": replay_offload,
                    "teacher_reference": str(REFERENCE) if reference_source == "checkpoint" else None,
                    "run_dir": str(run_dir),
                    "recipe": recipe,
                    "release": release if e4b else None,
                    "problems_per_round": problems_per_round,
                    "rollouts_per_problem": 8,
                    "min_graded_rollouts": 1 if token_opd else MIN_GRADED_ROLLOUTS,
                    "routing_strategy": routing_strategy,
                    **(
                        {"depth_difficulty_weight": depth_difficulty_weight}
                        if depth_difficulty_weight is not None
                        else {}
                    ),
                    "exclude_zero_of_eight": resolve_screen_filter(student_model, exclude_zero_of_eight),
                    **(
                        {"tasksync_min_one_from_round": tasksync_min_one_from_round}
                        if tasksync_min_one_from_round and resolve_screen_filter(student_model, exclude_zero_of_eight)
                        else {}
                    ),
                    "verified_swe_only": bool(verified_swe_only),
                    "updates": limit,
                    **({"stop_after_update": until} if until is not None else {}),
                    "lr_warmup_updates": warmup,
                    "oprd_anneal_updates": None if no_oprd else anneal,
                    "weight_decay": E4B_WEIGHT_DECAY if e4b else 0.0,
                    "rollout_sampling": {"thinking": True, "temperature": 1.0, "top_p": 1.0, "top_k": -1},
                    "eval_sampling": {"thinking": True, "temperature": 1.0, "top_p": 0.95, "top_k": 64},
                    "evaluation_updates": list(evaluation_updates(until or limit, **schedule_options)),
                    "evaluation_panel": evaluation_panel,
                    "evaluation_depths": list(evaluation_depths),
                    "support_top_k": None if no_oprd else SUPPORT_TOP_K,
                    "loop_backprop_passes": None if stock else int(last_pass_backprop),
                    **({"advantage_source": "sampled-token-opd", "teacher_replay": "parallel"} if token_opd else {}),
                    **({"update_trainer": "halo"} if update_trainer == "halo" else {}),
                    **(
                        {"depth_counts": resolve_depth_counts(problems_per_round, depth_counts)}
                        if no_swe or depth_counts is not None
                        else {}
                    ),
                    **no_swe_plan,
                    **({"recovery_interval": NO_SWE_RECOVERY_INTERVAL} if no_swe and not latest_optimizer_only else {}),
                    **({"archive_model_every": archive_model_every} if archive_model_every is not None else {}),
                    **({"latest_optimizer_only": True} if latest_optimizer_only else {}),
                    "milestones": {
                        i: schedule(i, student_model=student_model, lr_warmup_updates=warmup, oprd_anneal_updates=anneal)
                        for i in sorted({1, 5, 20, anneal - 1, anneal, limit, warmup})
                        if 1 <= i <= limit
                    },
                },
                indent=2,
            )
        )
        return
    retention = checkpoint_retention(run_dir, no_swe=no_swe, **evaluation)
    if archive_model_every is not None:
        retention["archive_model_every"] = archive_model_every
    if latest_optimizer_only:
        retention["latest_optimizer_only"] = True
    with checkpoint_run(run_dir, student_checkpoint(student_model), recipe, **retention) as checkpoints:
        if args.command == "draw":
            evaluate_if_due(run_dir, checkpoints.update, **schedule_options, **evaluation)
            draw_next(
                checkpoints,
                run_dir,
                student_model=student_model,
                problems_per_round=problems_per_round,
                exclude_zero_of_eight=exclude_zero_of_eight,
                tasksync_min_one_from_round=tasksync_min_one_from_round,
                verified_swe_only=verified_swe_only,
                no_swe=no_swe,
                no_swe_release=no_swe_release,
                depth_counts=depth_counts,
                random_depth_routing=random_depth_routing,
                depth_difficulty_weight=depth_difficulty_weight,
            )
        elif args.command in ("evaluate20", "evaluate"):
            update = PERMANENT_UPDATE_INTERVAL if args.command == "evaluate20" else args.update
            if update > checkpoints.update:
                raise ValueError(f"Update {update} has no published checkpoint")
            evaluate_milestone(run_dir, update, student_model=student_model, **evaluation)
        else:
            folder = run_dir / "rounds" / f"round-{args.round_index}"
            manifest = json.loads((folder / "round.json").read_bytes())
            if manifest["step"] != args.round_index:
                raise ValueError("Round number differs from the stored draw")
            evaluate_if_due(run_dir, checkpoints.update, **schedule_options, **evaluation)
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
                        lr_warmup_updates=lr_warmup_updates,
                        oprd_anneal_updates=oprd_anneal_updates,
                        update_trainer=update_trainer,
                        shared_replay=getattr(args, "shared_replay", "off"),
                    ),
                    cwd=ROOT,
                    check=True,
                )
                checkpoints.finish_round()
            evaluate_if_due(run_dir, checkpoints.update, **schedule_options, **evaluation)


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
    parser.add_argument("--no-swe", action="store_true", help="Draw 32 groups across the non-SWE catalog domains")
    parser.add_argument("--no-swe-release", help="Pin a different non-SWE catalog by release SHA-256")
    parser.add_argument("--last-pass-backprop", action="store_true", help="Train through the final core visit only")
    parser.add_argument("--reference-source", choices=REFERENCE_SOURCES)
    parser.add_argument("--guidance-direction", choices=GUIDANCE_DIRECTIONS)
    parser.add_argument("--prefix-reuse", choices=PREFIX_REUSE_MODES, default="all")
    parser.add_argument("--replay-offload", choices=REPLAY_OFFLOAD_MODES, default="adaptive")
    parser.add_argument("--update-trainer", choices=("legacy", "halo"), default="legacy")
    add_run_overrides(parser)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan").add_argument("--until-update", type=int)
    for name in ("draw", "evaluate20"):
        commands.add_parser(name)
    commands.add_parser("evaluate").add_argument("update", type=int)
    update_parser = commands.add_parser("update")
    update_parser.add_argument("round_index", type=int)
    update_parser.add_argument("--shared-replay", choices=("off", "verify", "offload", "balanced"), default="off")
    run(parser.parse_args())
