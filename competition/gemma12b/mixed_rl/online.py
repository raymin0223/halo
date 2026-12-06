"""Collect resumable local on-policy rounds on four GPUs and publish one Halo update per admitted round."""

# ruff: noqa: PLC0415, T201
import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
from collections import Counter, defaultdict, deque
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from pathlib import Path
from queue import Empty, SimpleQueue
from tempfile import NamedTemporaryFile, mkdtemp
from threading import Event
from time import monotonic

from competition.gemma12b.agents.serving import route_students, server
from competition.gemma12b.agents.support import MAX_TOKENS as SUPPORT_MAX_TOKENS
from competition.gemma12b.mixed_rl import oprd100, support_limits
from competition.gemma12b.mixed_rl.oprd_checkpoints import checkpoint_run
from competition.gemma12b.mixed_rl.oprd_replay import actor_alias
from competition.gemma12b.mixed_rl.pool import MATH_SCIENCE_DOMAIN, ROOT, atomic, canonical, catalog, verify_group
from competition.gemma12b.mixed_rl.prepare_round import FixtureUnscorable, prepare
from competition.gemma12b.mixed_rl.research import CITATION_MODE, CITATION_ROLLOUT_TOTAL_TOKENS
from competition.gemma12b.mixed_rl.software_limits import (
    GUEST_CPUS_ENV,
    PATCH_CPUS_ENV,
    guest_cpus,
    patch_cpus,
    patch_workers,
)

HERE = Path(__file__).resolve().parents[1]
FIRST_PORT = 19380
REPLICA_RETRY_SECONDS = 30
DEFAULT_SWE_ROLLOUT_WORKERS = 8
EXPANDED_SWE_ROLLOUT_WORKERS = 12
SWE_ROLLOUTS_PER_GUEST = 2
NO_SWE_SUPPORT_WORKERS = 24
NO_SWE_KNOWLEDGE_WORKERS = 24


def collect_one(
    folder,
    manifest,
    group,
    draw,
    task,
    student,
    customer,
    control=None,
    guest=None,
    *,
    customer_max_tokens=None,
    citation_total_tokens=CITATION_ROLLOUT_TOTAL_TOKENS,
):
    from competition.gemma12b.mixed_rl.tool_rollout import run_tool_domain

    identity = {k: manifest[k] for k in ("policy", "release", "step")}
    identity.update({k: group[k] for k in ("group", "id", "loop_num_passes")}, **draw)
    parent = folder / "episodes" / group["group"]
    parent.mkdir(parents=True, exist_ok=True)
    output = parent / f"{draw['index']}.json"
    if output.is_file():
        record = json.loads(output.read_bytes())
        if {k: record[k] for k in identity} != identity:
            raise ValueError(f"Cached episode belongs to another rollout: {output}")
        return output
    proof = support_limits.saved_limit(folder, manifest, group, draw, customer_max_tokens=customer_max_tokens)
    if proof:
        raise support_limits.CustomerLengthLimit(proof)
    if control is not None:
        control.result()
    attempt = Path(mkdtemp(prefix=f"trial-{draw['index']}-", dir=parent)) / "workspace"
    if task["domain"] == "software":
        from competition.gemma12b.mixed_rl.software_rollout import run_software

        evidence = run_software(task, student, draw["seed"], attempt, guest=guest)
    elif task["domain"] == "support":
        from competition.gemma12b.mixed_rl.support import run_support

        evidence = run_support(
            task,
            student,
            customer,
            draw["seed"],
            logprobs_mode="processed_logprobs",
            customer_max_tokens=customer_max_tokens,
        )
    elif task["domain"] == "research" and task.get("metadata", {}).get("reward_mode") == CITATION_MODE:
        evidence = run_tool_domain(task, student, draw["seed"], attempt, citation_total_tokens=citation_total_tokens)
    elif task["domain"] == MATH_SCIENCE_DOMAIN:
        from competition.gemma12b.mixed_rl.math_science import run_math_science

        evidence = run_math_science(task, student, draw["seed"], attempt)
    else:
        evidence = run_tool_domain(task, student, draw["seed"], attempt)
    if not evidence["student_turns"] or any(t["served_model"] != student[0] for t in evidence["student_turns"]):
        raise ValueError("No student trajectory from the requested rollout policy")
    atomic(output, canonical({**identity, "evidence": evidence}))
    return output


def citation_limit_for_round(folder, groups, tasks):
    """Resume partial citation rounds with the token budget of their saved trajectories."""
    saved_limits = set()
    for group in groups:
        if group["domain"] != "research" or tasks[group["id"]].get("metadata", {}).get("reward_mode") != CITATION_MODE:
            continue
        for draw in group["rollouts"]:
            path = folder / "episodes" / group["group"] / f"{draw['index']}.json"
            if path.is_file():
                evidence = json.loads(path.read_bytes())["evidence"]
                saved_limits.add(evidence.get("citation_total_tokens"))
    if len(saved_limits) > 1:
        raise ValueError("Cached citation episodes use different token budgets in the same round")
    return next(iter(saved_limits), CITATION_ROLLOUT_TOTAL_TOKENS)


def collect(folder, manifest, tasks, student, customer, controls, *, workers, spare=None, customer_max_tokens=None):
    # Independent domain queues keep slow guest preparation out of the other three GPU workloads.
    from competition.gemma12b.mixed_rl.patches import SWETestTimeout, grade_patches
    from competition.gemma12b.mixed_rl.software_rollout import IssueGuest

    outputs = []
    valid = Counter()
    retry_domains = set()
    completed = defaultdict(list)
    started = monotonic()
    citation_total_tokens = citation_limit_for_round(folder, manifest["groups"], tasks)
    with ExitStack() as stack:
        guests = {g["id"]: IssueGuest(g["id"]) for g in manifest["groups"] if g["domain"] == "software"}
        for guest in guests.values():
            stack.callback(guest.close)
        queues = {d: stack.enter_context(ThreadPoolExecutor(n)) for d, n in workers.items()}

        graders = stack.enter_context(ThreadPoolExecutor(4))
        warming = []

        def episode(group, draw):
            task = tasks[group["id"]]
            return collect_one(
                folder,
                manifest,
                group,
                draw,
                task,
                student[group["loop_num_passes"]],
                customer,
                controls.get(group["id"]),
                guests.get(group["id"]),
                customer_max_tokens=customer_max_tokens,
                citation_total_tokens=citation_total_tokens,
            )

        def warm_patch_cache(task, patches):
            guest = guests[task["id"]]
            try:
                grade_patches(task, patches, guest_socket=guest.socket, round_folder=folder)
            finally:
                guest.close()

        events = SimpleQueue()
        groups = manifest["groups"]
        for group in groups:
            verify_group(manifest, group)
        # Defer unprepared issues outside the actor queues so slow controls never occupy model workers.
        deferred = defaultdict(list)
        limit_issue_concurrency = workers.get("software", 0) > DEFAULT_SWE_ROLLOUT_WORKERS
        swe_running = Counter()
        swe_waiting = defaultdict(deque)
        total = sum(len(g["rollouts"]) for g in groups)
        support_left = sum(len(g["rollouts"]) for g in groups if g["domain"] == "support")
        remaining = Counter()
        for group in groups:
            remaining[group["loop_num_passes"]] += len(group["rollouts"])
        ready = Counter()

        def submit(group, draw, needs_model):
            nonlocal support_left
            if limit_issue_concurrency and needs_model and group["domain"] == "software":
                issue = group["id"]
                if swe_running[issue] >= SWE_ROLLOUTS_PER_GUEST:
                    swe_waiting[issue].append(draw)
                    return
                swe_running[issue] += 1
            key = group["loop_num_passes"]
            if needs_model:
                ready[key] += 1
            else:
                remaining[key] -= 1
                if group["domain"] == "support":
                    support_left -= 1
            future = queues[group["domain"]].submit(episode, group, draw)
            future.add_done_callback(lambda done: events.put(("done", (group, draw, needs_model, done))))

        def submit_prepared(group, draw, control):
            needs_model = not control.cancelled() and control.exception() is None
            submit(group, draw, needs_model)

        for draw_index in range(manifest["generations"]):
            for group in groups:
                draw = group["rollouts"][draw_index]
                control = controls.get(group["id"])
                cached = (folder / "episodes" / group["group"] / f"{draw['index']}.json").is_file()
                cached = cached or bool(
                    support_limits.saved_limit(folder, manifest, group, draw, customer_max_tokens=customer_max_tokens)
                )
                if cached or control is None:
                    submit(group, draw, not cached)
                elif control.done():
                    submit_prepared(group, draw, control)
                else:
                    deferred[control].append((group, draw))
        for control in deferred:
            control.add_done_callback(lambda done: events.put(("ready", done)))
        errors = []
        while len(outputs) < total:
            if spare is not None:
                spare(ready, remaining, support_left)
            try:
                kind, event = events.get(timeout=REPLICA_RETRY_SECONDS if spare is not None else None)
            except Empty:
                continue
            if kind == "ready":
                for group, draw in deferred.pop(event):
                    submit_prepared(group, draw, event)
                continue
            group, draw, needs_model, future = event
            if needs_model:
                depth = group["loop_num_passes"]
                remaining[depth] -= 1
                ready[depth] -= 1
                if group["domain"] == "support":
                    support_left -= 1
                if limit_issue_concurrency and group["domain"] == "software":
                    issue = group["id"]
                    swe_running[issue] -= 1
                    if swe_waiting[issue]:
                        submit(group, swe_waiting[issue].popleft(), True)
            try:
                path = future.result()
                outputs.append(path)
                valid[group["group"]] += 1
            except Exception as exc:
                # Preserve seed and successful peer episodes for a retry after the failure is fixed.
                if not isinstance(exc, (FixtureUnscorable, support_limits.CustomerLengthLimit)):
                    retry_domains.add(group["domain"])
                errors.append((group["id"], draw["index"], repr(exc)))
                print(f"episode error {errors[-1]}", flush=True)
                failure = folder / "episode-errors" / group["group"] / f"{draw['index']}.json"
                atomic(
                    failure,
                    canonical(
                        {
                            **{k: manifest[k] for k in ("policy", "release", "step")},
                            **{k: group[k] for k in ("group", "id", "loop_num_passes")},
                            **draw,
                            "infrastructure_error": repr(exc)[:500],
                            **(
                                {"inconclusive_reason": support_limits.REASON, "customer_limit": exc.proof}
                                if isinstance(exc, support_limits.CustomerLengthLimit)
                                else {}
                            ),
                        }
                    ),
                )
                outputs.append(failure)
            else:
                if group["domain"] == "software":
                    peers = completed[group["group"]]
                    peers.append(path)
                    if len(peers) == len(group["rollouts"]):
                        patches = [json.loads(p.read_bytes())["evidence"].get("patch") for p in peers]
                        patches = [patch for patch in patches if isinstance(patch, str)]
                        warming.append(graders.submit(warm_patch_cache, tasks[group["id"]], patches))
                print(
                    f"round {manifest['step']} receipts {len(outputs)}/{total} "
                    f"{group['domain']} depth={group['loop_num_passes']} elapsed={monotonic() - started:.0f}s",
                    flush=True,
                )
        if spare is not None:
            spare(Counter(), Counter(), 0)
        for warm in warming:
            try:
                warm.result()
            except SWETestTimeout as exc:
                print(f"SWE test timed out; affected patches will remain ungraded: {exc}", flush=True)
            except Exception as exc:
                print(f"Native SWE cache warmup failed; the final grader will retry: {exc!r}", flush=True)
    if errors:
        atomic(folder / "collection-errors.json", canonical(errors))
        for domain in sorted(retry_domains):
            if not any(
                valid[g["group"]] >= min(2, len(g["rollouts"])) for g in manifest["groups"] if g["domain"] == domain
            ):
                raise RuntimeError(
                    f"No {domain} group with enough receipts after infrastructure errors; "
                    "retained successful episodes for retry"
                )
    with NamedTemporaryFile(dir=folder, delete=False) as stream:
        for path in sorted(outputs):
            with path.open("rb") as source:
                shutil.copyfileobj(source, stream)
            stream.write(b"\n")
    Path(stream.name).replace(folder / "receipts.jsonl")


def training_env():
    env = os.environ.copy()
    runtime = oprd100.TRAINING_RUNTIME
    site = runtime / "lib/python3.12/site-packages"
    libs = [str(site / "torch/lib"), *(str(p) for p in sorted(site.glob("nvidia/*/lib")))]
    if env.get("LD_LIBRARY_PATH"):
        libs.append(env["LD_LIBRARY_PATH"])
    env.update(
        LD_LIBRARY_PATH=":".join(libs),
        PYTHONPATH=str(ROOT),
        HF_HUB_OFFLINE="1",
        HF_HOME=str(ROOT / "private_record/cache/huggingface"),
        TOKENIZERS_PARALLELISM="false",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        OMP_NUM_THREADS="4",
        PYTHONNOUSERSITE="1",
    )
    return runtime / "bin/python", env


def student_server(checkpoint, policy, folder, depth, gpu, port, *, cancel=None):
    alias = actor_alias(policy, depth)
    return server(
        checkpoint,
        alias,
        port,
        str(gpu),
        folder / f"serve-p{depth}-gpu{gpu}.log",
        images=False,
        sequences_per_replica=32 if depth == 1 else 16,
        launch_command=[
            "env",
            "HALO_OPRD_ROLLOUT=1",
            "bash",
            str(HERE / "looped/vllm_serve.sh"),
            str(checkpoint),
            alias,
            str(port),
            str(gpu),
            str(depth),
        ],
        cancel=cancel,
    )


def extra_depth(ready, assigned):
    """Choose a depth with more runnable episodes than assigned GPUs."""
    return max(
        (d for d, count in ready.items() if count > assigned[d]),
        key=lambda d: ready[d] * (d + 1) / (assigned[d] + 1),
        default=None,
    )


class RolloutSlot:
    """Serialize server shutdown and startup on a single physical GPU."""

    def __init__(self, stack, gpu, depth, url, owner, routes, factory, *, failed=False):
        self.gpu = gpu
        self.depth = depth
        self.url = url
        self.transition = None
        self.retry_at = monotonic() + REPLICA_RETRY_SECONDS if failed else 0
        self.owner = owner
        self.routes = routes
        self.factory = factory
        self.cancel = Event()
        self.thread = stack.enter_context(ThreadPoolExecutor(1))
        stack.callback(self.stop_startup)

    def stop_startup(self):
        self.cancel.set()

    def move(self, depth):
        self.depth = depth
        self.url = None
        self.cancel.set()
        self.cancel = Event()
        self.transition = self.thread.submit(self.replace, depth, self.cancel)

    def available(self):
        if self.transition is not None and self.transition.done():
            self.url = self.transition.result()
            self.transition = None
            if self.url is None and self.depth is not None:
                self.depth = None
                self.retry_at = monotonic() + REPLICA_RETRY_SECONDS
        return monotonic() >= self.retry_at

    def replace(self, depth, cancel):
        self.owner.close()
        if depth is None or cancel.is_set():
            return
        try:
            url = self.owner.enter_context(self.factory(depth, self.gpu, cancel))
        except CancelledError:
            return
        except Exception as exc:
            print(f"GPU {self.gpu} extra depth-{depth} startup failed: {exc!r}", flush=True)
            return
        if cancel.is_set():
            self.owner.close()
            return
        self.routes.add(depth, url)
        self.owner.callback(self.routes.remove, depth, url)
        print(f"GPU {self.gpu} now serving depth-{depth} student at {url}", flush=True)
        return url


def round_servers(stack, checkpoint, policy, folder, manifest, *, customer_max_tokens=None):
    pending = Counter()
    need_customer = False
    for g in manifest["groups"]:
        for draw in g["rollouts"]:
            saved = folder / "episodes" / g["group"] / f"{draw['index']}.json"
            if saved.exists() or support_limits.saved_limit(
                folder, manifest, g, draw, customer_max_tokens=customer_max_tokens
            ):
                continue
            pending[g["loop_num_passes"]] += 1
            need_customer |= g["domain"] == "support"

    # Keep a home for each unfinished depth, including issues waiting for CPU fixture controls.
    depths = [d if pending[d] else None for d in (1, 2, 3)] + [0 if need_customer else None]
    assigned = Counter(depths)
    for gpu, depth in enumerate(depths):
        if depth is None:
            depths[gpu] = extra_depth(pending, assigned)
            assigned[depths[gpu]] += 1

    owners = [stack.enter_context(ExitStack()) for _ in depths]
    customer = "gemma-base"

    def launch(depth, gpu, cancel=None):
        if depth == 0:
            return server(oprd100.REFERENCE, customer, FIRST_PORT, str(gpu), folder / "customer.log", images=False)
        return student_server(checkpoint, policy, folder, depth, gpu, FIRST_PORT + 1 + gpu, cancel=cancel)

    raw = {}
    failed = {}
    with ThreadPoolExecutor(4) as start:
        futures = {
            start.submit(owners[gpu].enter_context, launch(depth, gpu)): gpu
            for gpu, depth in enumerate(depths)
            if depth is not None
        }
        for future in as_completed(futures):
            gpu = futures[future]
            try:
                raw[gpu] = future.result()
            except Exception as exc:
                failed[gpu] = exc
            else:
                print(f"GPU {gpu} server ready depth={depths[gpu]} {raw[gpu]}", flush=True)
    for gpu, exc in failed.items():
        if not any(depths[live] == depths[gpu] for live in raw):
            print(f"GPU {gpu} required rollout server failed at depth={depths[gpu]}: {exc!r}", flush=True)
            raise exc
        print(f"GPU {gpu} optional rollout replica unavailable: {exc!r}", flush=True)

    customer_url = raw.pop(3) if need_customer else None
    primaries = {depths[gpu]: url for gpu, url in raw.items()}
    routes, urls = stack.enter_context(route_students(primaries))
    for gpu, url in raw.items():
        depth = depths[gpu]
        if url != primaries[depth]:
            routes.add(depth, url)
        owners[gpu].callback(routes.remove, depth, url)
    students = {d: (actor_alias(policy, d), urls.get(d)) for d in (1, 2, 3)}
    slots = [
        RolloutSlot(
            stack,
            gpu,
            None if gpu in failed else depth,
            raw.get(gpu),
            owners[gpu],
            routes,
            launch,
            failed=gpu in failed,
        )
        for gpu, depth in enumerate(depths)
    ]

    def rebalance(ready, remaining, support_left):
        available = [slot for slot in slots if slot.available()]
        assigned = Counter(slot.depth for slot in available)
        for slot in available:
            depth = slot.depth
            if depth == 0 and support_left:
                continue
            target = extra_depth(ready, assigned)
            if depth == target:
                continue
            if remaining[depth] and (
                target is None
                or assigned[depth] <= max(1, ready[depth])
                or not routes.release_idle_replica(depth, slot.url)
            ):
                continue
            assigned[depth] -= 1
            assigned[target] += 1
            slot.move(target)

    return students, (customer, customer_url), rebalance


def bind_swe_grading(run_dir):
    """Keep the SWE resource policy fixed while resuming a recorded run."""
    path = run_dir / "swe-grading.json"
    saved = json.loads(path.read_bytes()) if path.is_file() else None
    if saved is not None:
        os.environ.setdefault(PATCH_CPUS_ENV, str(saved["patch_cpus"]))
        os.environ.setdefault(GUEST_CPUS_ENV, str(saved.get("guest_cpus", 4)))
    cpus = patch_cpus()
    guest = guest_cpus()
    patch_workers(cpus)
    settings = {"patch_cpus": cpus, "guest_cpus": guest}
    if saved is not None:
        if {"guest_cpus": 4, **saved} != settings:
            raise ValueError("This run already uses another SWE grading profile. Choose a new run directory.")
    else:
        if (cpus, guest) != (2, 4) and any((run_dir / "rounds").glob("round-*/round.json")):
            raise ValueError("This historical run used the default SWE grading profile. Choose a new run directory.")
        atomic(path, canonical(settings))


def train(
    run_dir,
    until,
    *,
    student_model="12b",
    problems_per_round=None,
    exclude_zero_of_eight=None,
    verified_swe_only=None,
    reference_source=None,
    guidance_direction=None,
    prefix_reuse="all",
    replay_offload="adaptive",
    swe_rollout_workers=DEFAULT_SWE_ROLLOUT_WORKERS,
    no_swe=False,
    last_pass_backprop=False,
):
    reference_source, guidance_direction = oprd100.resolve_guidance(
        student_model, reference_source, guidance_direction
    )
    run_dir, recipe = oprd100.run_settings(
        run_dir,
        reference_source,
        guidance_direction,
        student_model=student_model,
        problems_per_round=problems_per_round,
        exclude_zero_of_eight=exclude_zero_of_eight,
        verified_swe_only=verified_swe_only,
        no_swe=no_swe,
        last_pass_backprop=last_pass_backprop,
    )
    if not no_swe:
        bind_swe_grading(run_dir)
    initial = oprd100.student_checkpoint(student_model)
    retention = oprd100.checkpoint_retention(run_dir, no_swe=no_swe)
    customer_max_tokens = SUPPORT_MAX_TOKENS if student_model in oprd100.E4B_STUDENT_MODELS else None
    runtime, env = training_env()
    release, tasks = None, {}
    while True:
        with checkpoint_run(run_dir, initial, recipe, **retention) as state:
            oprd100.evaluate_if_due(run_dir, state.update, student_model=student_model)
            if state.update >= until:
                return
            index, checkpoint = state.next_round, state.student
            oprd100.draw_next(
                state,
                run_dir,
                student_model=student_model,
                problems_per_round=problems_per_round,
                exclude_zero_of_eight=exclude_zero_of_eight,
                **({"verified_swe_only": verified_swe_only} if verified_swe_only is not None else {}),
                **({"no_swe": True} if no_swe else {}),
            )
        folder = run_dir / "rounds" / f"round-{index}"
        manifest = json.loads((folder / "round.json").read_bytes())
        if not (folder / "receipts.jsonl").exists():
            if manifest["release"] != release:
                release, rows = catalog(manifest["release"])
                tasks = {t["id"]: t for t in rows}
            workers = {"support": 16, "app": 16, "research": 16}
            if no_swe:
                # Support holds a dedicated customer GPU. Knowledge episodes are single-call.
                workers["support"] = NO_SWE_SUPPORT_WORKERS
            else:
                workers["software"] = swe_rollout_workers
            if any(g["domain"] == MATH_SCIENCE_DOMAIN for g in manifest["groups"]):
                workers[MATH_SCIENCE_DOMAIN] = NO_SWE_KNOWLEDGE_WORKERS if no_swe else 16
            with ThreadPoolExecutor(4) as prep, ExitStack() as stack:
                controls = {
                    g["id"]: prep.submit(prepare, tasks[g["id"]])
                    for g in manifest["groups"]
                    if g["domain"] == "software"
                }
                students, customer, spare = round_servers(
                    stack, checkpoint, manifest["policy"], folder, manifest, customer_max_tokens=customer_max_tokens
                )
                collect(
                    folder,
                    manifest,
                    tasks,
                    students,
                    customer,
                    controls,
                    workers=workers,
                    spare=spare,
                    customer_max_tokens=customer_max_tokens,
                )
        if not (folder / "graded.json").exists():
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "competition.gemma12b.mixed_rl.rewards",
                    folder / "round.json",
                    folder / "receipts.jsonl",
                    folder / "graded.json",
                    "--workers",
                    "8",
                ],
                check=True,
            )
        subprocess.run(
            [
                runtime,
                "-m",
                "competition.gemma12b.mixed_rl.oprd100",
                "--run-dir",
                run_dir,
                "--student-model",
                student_model,
                "--reference-source",
                reference_source,
                "--guidance-direction",
                guidance_direction,
                "--prefix-reuse",
                prefix_reuse,
                "--replay-offload",
                replay_offload,
                *(["--no-swe"] if no_swe else []),
                *(["--last-pass-backprop"] if last_pass_backprop else []),
                "update",
                str(index),
            ],
            cwd=ROOT,
            env=env,
            check=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--student-model", choices=oprd100.STUDENT_MODELS, default="12b")
    parser.add_argument(
        "--problems-per-round", type=int, choices=oprd100.ROUND_SIZES, help="E4B: 16 or 32 (default: 32)"
    )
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
    parser.add_argument("--reference-source", choices=oprd100.REFERENCE_SOURCES)
    parser.add_argument("--guidance-direction", choices=oprd100.GUIDANCE_DIRECTIONS)
    parser.add_argument("--prefix-reuse", choices=oprd100.PREFIX_REUSE_MODES, default="all")
    parser.add_argument("--replay-offload", choices=oprd100.REPLAY_OFFLOAD_MODES, default="adaptive")
    parser.add_argument(
        "--swe-rollout-workers",
        type=int,
        choices=(DEFAULT_SWE_ROLLOUT_WORKERS, EXPANDED_SWE_ROLLOUT_WORKERS),
        default=DEFAULT_SWE_ROLLOUT_WORKERS,
        help="Concurrent SWE rollouts. The higher setting limits each guest to two active rollouts.",
    )
    parser.add_argument("--swe-patch-cpus", type=int, choices=(2, 4), help="CPU quota per SWE patch (default: 2)")
    parser.add_argument("--swe-guest-cpus", type=int, choices=(4, 8), help="vCPUs per SWE guest (default: 4)")
    parser.add_argument("--until-update", type=int)
    args = parser.parse_args()
    if args.swe_patch_cpus is not None:
        os.environ[PATCH_CPUS_ENV] = str(args.swe_patch_cpus)
    if args.swe_guest_cpus is not None:
        os.environ[GUEST_CPUS_ENV] = str(args.swe_guest_cpus)
        if args.swe_guest_cpus == 8:
            os.environ.setdefault(PATCH_CPUS_ENV, "4")
    if not args.no_swe:
        try:
            patch_cpus()
        except ValueError as exc:
            parser.error(str(exc))
    limit = oprd100.update_limit(args.student_model)
    until = limit if args.until_update is None else args.until_update
    if not 1 <= until <= limit:
        parser.error(f"--until-update must be between 1 and {limit} for {args.student_model}")
    try:
        target, _ = oprd100.run_settings(
            args.run_dir,
            args.reference_source,
            args.guidance_direction,
            student_model=args.student_model,
            problems_per_round=args.problems_per_round,
            exclude_zero_of_eight=args.exclude_zero_of_eight,
            verified_swe_only=args.verified_swe_only,
            no_swe=args.no_swe,
            last_pass_backprop=args.last_pass_backprop,
        )
    except ValueError as exc:
        parser.error(str(exc))
    target.mkdir(exist_ok=True, parents=True)
    with (target / ".online.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(
            target,
            until,
            student_model=args.student_model,
            problems_per_round=args.problems_per_round,
            exclude_zero_of_eight=args.exclude_zero_of_eight,
            verified_swe_only=args.verified_swe_only,
            reference_source=args.reference_source,
            guidance_direction=args.guidance_direction,
            prefix_reuse=args.prefix_reuse,
            replay_offload=args.replay_offload,
            swe_rollout_workers=args.swe_rollout_workers,
            no_swe=args.no_swe,
            last_pass_backprop=args.last_pass_backprop,
        )
