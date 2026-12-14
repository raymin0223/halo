"""Collect on-policy episodes with optional shared-filesystem workers and publish one Halo update per admitted round."""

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
from competition.gemma12b.dev_dataset import APPWORLD_MAX_EPISODE_OUTPUT_TOKENS, SUPPORT_CUSTOMER_MAX_OUTPUT_TOKENS
from competition.gemma12b.mixed_rl import appworld_native, oprd100, rollout_tail, support_limits
from competition.gemma12b.mixed_rl.oprd_checkpoints import checkpoint_run
from competition.gemma12b.mixed_rl.oprd_replay import actor_alias
from competition.gemma12b.mixed_rl.pool import MATH_SCIENCE_DOMAIN, ROOT, atomic, canonical, catalog, verify_group
from competition.gemma12b.mixed_rl.prepare_round import FixtureUnscorable, prepare
from competition.gemma12b.mixed_rl.research import CITATION_ROLLOUT_TOTAL_TOKENS, uses_research_sections
from competition.gemma12b.mixed_rl.rollout_queue import SharedRound, streaming_grades
from competition.gemma12b.mixed_rl.software_limits import (
    GUEST_CPUS_ENV,
    PATCH_CPUS_ENV,
    guest_cpus,
    patch_cpus,
    patch_workers,
)
from competition.gemma12b.mixed_rl.support_prompt import (
    SUPPORT_DOMAINS,
    SUPPORT_ROLE_GUIDANCE_VERSION,
    TELECOM_ROLE_GUIDANCE_V2,
    guidance_evidence,
)
from competition.gemma12b.mixed_rl.tool_rollout import TASKSYNC_MAX_EPISODE_OUTPUT_TOKENS
from competition.gemma12b.native_e4b import is_stock_e4b

HERE = Path(__file__).resolve().parents[1]
FIRST_PORT = 19380
REPLICA_RETRY_SECONDS = 30
DEFAULT_APP_ROLLOUT_WORKERS = 16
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
    support_role_guidance=SUPPORT_ROLE_GUIDANCE_VERSION,
    citation_total_tokens=CITATION_ROLLOUT_TOTAL_TOKENS,
    appworld_max_episode_output_tokens=None,
    tasksync_max_episode_output_tokens=TASKSYNC_MAX_EPISODE_OUTPUT_TOKENS,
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
        if task["domain"] == "support" and "support_role_guidance" in manifest:
            evidence = record["evidence"]
            saved_guidance = evidence.get("support_role_guidance", evidence.get("telecom_role_guidance", False))
            if saved_guidance != support_role_guidance:
                raise ValueError(f"Cached support episode uses a different agent prompt: {output}")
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
            support_role_guidance=support_role_guidance,
        )
    elif uses_research_sections(task):
        evidence = run_tool_domain(task, student, draw["seed"], attempt, citation_total_tokens=citation_total_tokens)
    elif task.get("source") == appworld_native.SOURCE:
        evidence = run_tool_domain(
            task, student, draw["seed"], attempt, appworld_max_episode_output_tokens=appworld_max_episode_output_tokens
        )
    elif task.get("source") == "tasksync":
        evidence = run_tool_domain(
            task, student, draw["seed"], attempt, tasksync_max_episode_output_tokens=tasksync_max_episode_output_tokens
        )
    elif task["domain"] == MATH_SCIENCE_DOMAIN:
        from competition.gemma12b.mixed_rl.math_science import run_math_science

        evidence = run_math_science(task, student, draw["seed"], attempt)
    else:
        evidence = run_tool_domain(task, student, draw["seed"], attempt)
    if not evidence["student_turns"] or any(t["served_model"] != student[0] for t in evidence["student_turns"]):
        raise ValueError("No student trajectory from the requested rollout policy")
    atomic(output, canonical({**identity, "evidence": evidence}))
    return output


def collect_staged(folder, manifest, group, draw, task, student, customer, **options):
    """Keep customer token-limit evidence across both local and auxiliary process boundaries."""
    try:
        collect_one(folder, manifest, group, draw, task, student, customer, **options)
    except support_limits.CustomerLengthLimit as exc:
        identity = {k: manifest[k] for k in ("policy", "release", "step")}
        identity.update({k: group[k] for k in ("group", "id", "loop_num_passes")}, **draw)
        path = folder / "episode-errors" / group["group"] / f"{draw['index']}.json"
        atomic(
            path,
            canonical(
                {
                    **identity,
                    **guidance_evidence(options["support_role_guidance"]),
                    "customer_limit": exc.proof,
                    "inconclusive_reason": support_limits.REASON,
                }
            ),
        )
        return "limit"
    return "ok"


def citation_limit_for_round(folder, groups, tasks):
    """Resume partial citation rounds with the token budget of their saved trajectories."""
    saved_limits = set()
    for group in groups:
        if not uses_research_sections(tasks[group["id"]]):
            continue
        for draw in group["rollouts"]:
            path = folder / "episodes" / group["group"] / f"{draw['index']}.json"
            if path.is_file():
                evidence = json.loads(path.read_bytes())["evidence"]
                saved_limits.add(evidence.get("citation_total_tokens"))
    if len(saved_limits) > 1:
        raise ValueError("Cached citation episodes use different token budgets in the same round")
    return next(iter(saved_limits), CITATION_ROLLOUT_TOTAL_TOKENS)


def episode_setting_for_round(folder, groups, tasks, *, match, field, default, legacy=None, include_errors=False):
    """Resume matching episodes with the setting their saved trajectories used."""
    task_field, task_value = match
    saved_settings = set()
    for group in groups:
        if tasks[group["id"]].get(task_field) != task_value:
            continue
        for draw in group["rollouts"]:
            relative = Path(group["group"]) / f"{draw['index']}.json"
            path = folder / "episodes" / relative
            if path.is_file():
                evidence = json.loads(path.read_bytes())["evidence"]
                saved_settings.add(evidence.get(field, legacy))
            elif include_errors and (failure := folder / "episode-errors" / relative).is_file():
                record = json.loads(failure.read_bytes())
                if record.get("inconclusive_reason") != rollout_tail.REASON:
                    saved_settings.add(record.get(field, legacy))
    if len(saved_settings) > 1:
        raise ValueError(f"Cached {task_value} episodes disagree on {field}")
    return next(iter(saved_settings), default)


def support_customer_limit_for_round(folder, groups, default, legacy):
    """Use the same customer output limit when resuming an unfinished round."""
    saved_limits = set()
    for group in groups:
        if group["domain"] != "support":
            continue
        for draw in group["rollouts"]:
            path = folder / "episodes" / group["group"] / f"{draw['index']}.json"
            if path.is_file():
                evidence = json.loads(path.read_bytes())["evidence"]
                saved_limits.add(evidence.get("customer_max_tokens", legacy))
    if len(saved_limits) > 1:
        raise ValueError("Cached τ² episodes use different customer output limits in the same round")
    return next(iter(saved_limits), default)


def build_rollout_order(manifest, tasks, *, prioritize_long_two_pass=False):
    order = [
        (group, group["rollouts"][draw_index])
        for draw_index in range(manifest["generations"])
        for group in manifest["groups"]
    ]
    if not prioritize_long_two_pass:
        return order

    priorities = {
        "app": ("source", {"tasksync": 0, appworld_native.SOURCE: 1}),
        "support": ("subdomain", {"airline": 0}),
    }
    for domain, (field, priority) in priorities.items():
        slots = [
            slot
            for slot, (group, _) in enumerate(order)
            if group["domain"] == domain and group["loop_num_passes"] == 2
        ]
        prioritized = sorted(
            (order[slot] for slot in slots),
            key=lambda rollout, field=field, priority=priority: priority.get(
                tasks[rollout[0]["id"]].get(field), len(priority)
            ),
        )
        for slot, rollout in zip(slots, prioritized, strict=True):
            order[slot] = rollout
    return order


def rollout_options(
    folder, manifest, tasks, customer_max_tokens, telecom_role_guidance, appworld_max_episode_output_tokens
):
    """Resolve saved budgets once so both hosts use identical sampling and prompt settings."""
    citation_total_tokens = citation_limit_for_round(folder, manifest["groups"], tasks)
    appworld_max_episode_output_tokens = episode_setting_for_round(
        folder,
        manifest["groups"],
        tasks,
        match=("source", appworld_native.SOURCE),
        field="max_episode_output_tokens",
        default=appworld_max_episode_output_tokens,
    )
    tasksync_max_episode_output_tokens = episode_setting_for_round(
        folder,
        manifest["groups"],
        tasks,
        match=("source", "tasksync"),
        field="max_episode_output_tokens",
        default=TASKSYNC_MAX_EPISODE_OUTPUT_TOKENS,
    )
    support_guidance = manifest.get("support_role_guidance")
    if support_guidance is None:
        support_guidance = {
            "telecom": episode_setting_for_round(
                folder,
                manifest["groups"],
                tasks,
                match=("subdomain", "telecom"),
                field="telecom_role_guidance",
                default=TELECOM_ROLE_GUIDANCE_V2 if telecom_role_guidance is True else telecom_role_guidance,
                legacy=False,
                include_errors=True,
            )
        }
    return {
        "customer_max_tokens": customer_max_tokens,
        "support_guidance": support_guidance,
        "citation_total_tokens": citation_total_tokens,
        "appworld_max_episode_output_tokens": appworld_max_episode_output_tokens,
        "tasksync_max_episode_output_tokens": tasksync_max_episode_output_tokens,
    }


def episode_options(options, task):
    guidance = options["support_guidance"].get(task.get("subdomain"), False)
    return {k: v for k, v in options.items() if k != "support_guidance"} | {"support_role_guidance": guidance}


def collect(
    folder,
    manifest,
    tasks,
    student,
    customer,
    controls,
    *,
    workers,
    spare=None,
    customer_max_tokens=None,
    telecom_role_guidance=True,
    appworld_max_episode_output_tokens=None,
    prioritize_long_two_pass=False,
    shared=None,
    tail=None,
    grade=None,
):
    # Independent domain queues keep slow guest preparation out of the other three GPU workloads.
    from competition.gemma12b.mixed_rl.patches import SWETestTimeout, grade_patches
    from competition.gemma12b.mixed_rl.software_rollout import IssueGuest

    outputs = []
    if shared:
        grade = shared.grade
    skipped = rollout_tail.decision(folder, manifest)
    if skipped:
        tail = None
    if tail and grade is None:
        raise ValueError("Tail cutoff needs streaming verifier results")
    if tail:
        print(
            f"round {manifest['step']} rollout tail policy remaining_rollouts={rollout_tail.REMAINING} "
            f"grace_seconds={rollout_tail.GRACE_SECONDS} min_graded_per_group={rollout_tail.MIN_GRADED} "
            f"sources=all depths={','.join(map(str, rollout_tail.DEPTHS))}",
            flush=True,
        )

    def timeout_receipt(record):
        path = folder / "episode-errors" / record["group"] / f"{record['index']}.json"
        atomic(path, canonical(record))
        outputs.append(path)
        if grade:
            grade(path)

    valid = Counter()
    retry_domains = set()
    completed = defaultdict(list)
    started = monotonic()
    options = (
        shared.options
        if shared
        else rollout_options(
            folder, manifest, tasks, customer_max_tokens, telecom_role_guidance, appworld_max_episode_output_tokens
        )
    )
    support_guidance = options["support_guidance"]
    tasksync_max_episode_output_tokens = options["tasksync_max_episode_output_tokens"]
    if any(tasks[group["id"]].get("source") == "tasksync" for group in manifest["groups"]):
        print(
            f"round {manifest['step']} TaskSync episode output budget: {tasksync_max_episode_output_tokens}",
            flush=True,
        )
    with ExitStack() as stack:
        guests = {g["id"]: IssueGuest(g["id"]) for g in manifest["groups"] if g["domain"] == "software"}
        for guest in guests.values():
            stack.callback(guest.close)
        queues = {d: stack.enter_context(ThreadPoolExecutor(n)) for d, n in workers.items()}

        graders = stack.enter_context(ThreadPoolExecutor(4))
        warming = []

        def episode(group, draw, needs_model):
            task = tasks[group["id"]]
            if tail and needs_model and rollout_tail.eligible(group):
                return tail.run_local(
                    group, draw, student[group["loop_num_passes"]], customer, episode_options(options, task)
                )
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
                **episode_options(options, task),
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
            future = queues[group["domain"]].submit(episode, group, draw, needs_model)
            future.add_done_callback(lambda done: events.put(("done", (group, draw, needs_model, done))))

        def submit_prepared(group, draw, control):
            needs_model = not control.cancelled() and control.exception() is None
            submit(group, draw, needs_model)

        order = build_rollout_order(manifest, tasks, prioritize_long_two_pass=prioritize_long_two_pass or bool(shared))
        if prioritize_long_two_pass or shared:
            print(
                f"round {manifest['step']} rollout order: long 2-pass first (TaskSync, AppWorld, airline)", flush=True
            )
        for group, draw in order:
            if (record := skipped.get((group["group"], draw["index"]))) is not None:
                timeout_receipt(record)
                remaining[group["loop_num_passes"]] -= 1
                continue
            control = controls.get(group["id"])
            cached = (folder / "episodes" / group["group"] / f"{draw['index']}.json").is_file()
            cached = cached or bool(
                support_limits.saved_limit(folder, manifest, group, draw, customer_max_tokens=customer_max_tokens)
            )
            if shared and not cached and group["domain"] != "software":
                shared.enqueue(group, draw)
            elif cached or control is None:
                submit(group, draw, not cached)
            elif control.done():
                submit_prepared(group, draw, control)
            else:
                deferred[control].append((group, draw))
        for control in deferred:
            control.add_done_callback(lambda done: events.put(("ready", done)))
        errors = []
        while len(outputs) < total:
            if shared:
                shared.dispatch(submit, events)
            if spare is not None:
                spare(ready, remaining, support_left)
            try:
                timeout = REPLICA_RETRY_SECONDS if spare is not None else None
                kind, event = events.get(timeout=1 if shared or (tail and tail.since is not None) else timeout)
            except Empty:
                if tail and tail.since is not None:
                    # Drain any auxiliary completions that arrived during the timed wait first.
                    if shared:
                        shared.dispatch(submit, events)
                    if not events.empty() or (shared and shared.pending):
                        continue
                    remote = {(g["group"], r["index"]) for g, r in shared.assigned.values()} if shared else set()
                    skipped = tail.cut(monotonic(), auxiliary=remote)
                    if skipped:
                        if shared:
                            shared.cancel_tail()
                        for record in skipped.values():
                            timeout_receipt(record)
                        break
                continue
            if kind == "ready":
                for group, draw in deferred.pop(event):
                    submit_prepared(group, draw, event)
                continue
            group, draw, needs_model, future = event
            if needs_model:
                depth = group["loop_num_passes"]
                remaining[depth] -= 1
                if kind == "done":
                    ready[depth] -= 1
                    if shared and group["domain"] != "software":
                        shared.local_finished(group)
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
                            "collection_error_type": type(exc).__name__,
                            **guidance_evidence(support_guidance.get(tasks[group["id"]].get("subdomain"), False)),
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
                host = f" host={'auxiliary' if kind == 'auxiliary' else 'main'}" if shared else ""
                print(
                    f"round {manifest['step']} receipts {len(outputs)}/{total} "
                    f"{group['domain']} depth={group['loop_num_passes']}{host} elapsed={monotonic() - started:.0f}s",
                    flush=True,
                )
            if tail:
                tail.completed(group, draw, monotonic())
            if grade:
                grade(outputs[-1])
        if spare is not None:
            spare(Counter(), Counter(), 0)
        if tail and tail.since is not None:
            ended = monotonic()
            print(
                f"round {manifest['step']} tail cutoff timeout_ungraded={len(skipped)} "
                f"auxiliary={sum(r['host'] == 'auxiliary' for r in skipped.values())} "
                f"waited={ended - tail.since:.1f}s elapsed={ended - started:.1f}s",
                flush=True,
            )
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
            if not any(valid[g["group"]] for g in manifest["groups"] if g["domain"] == domain):
                raise RuntimeError(
                    f"No {domain} group with enough receipts after infrastructure errors; "
                    "retained successful episodes for retry"
                )
    with NamedTemporaryFile(dir=folder, delete=False) as stream:
        for path in outputs if shared else sorted(outputs):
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


def student_server(checkpoint, policy, folder, depth, gpu, port, *, cancel=None, auxiliary=False):
    alias = actor_alias(policy, depth)
    config = Path(checkpoint) / "config.json"
    if config.is_file() and is_stock_e4b(json.loads(config.read_bytes())):
        if depth != 1:
            raise ValueError("Stock E4B supports only depth 1")
        launch_command = [
            "bash", str(HERE / "agents/serve.sh"), str(checkpoint), alias, str(port), str(gpu), "e4b-rollout",
        ]
    else:
        launch_command = [
            "env", "HALO_OPRD_ROLLOUT=1", "bash", str(HERE / "looped/vllm_serve.sh"),
            str(checkpoint), alias, str(port), str(gpu), str(depth),
        ]
    return server(
        checkpoint,
        alias,
        port,
        str(gpu),
        folder / f"serve-p{depth}-gpu{gpu}.log",
        images=False,
        sequences_per_replica=32 if depth == 1 else 16,
        launch_command=launch_command,
        cancel=cancel,
        separate_session=not auxiliary,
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


def round_servers(stack, checkpoint, policy, folder, manifest, *, customer_max_tokens=None, auxiliary_gpus=None):
    pending = Counter()
    need_customer = False
    skipped = rollout_tail.decision(folder, manifest)
    for g in manifest["groups"]:
        for draw in g["rollouts"]:
            if (g["group"], draw["index"]) in skipped:
                continue
            saved = folder / "episodes" / g["group"] / f"{draw['index']}.json"
            if saved.exists() or support_limits.saved_limit(
                folder, manifest, g, draw, customer_max_tokens=customer_max_tokens
            ):
                continue
            pending[g["loop_num_passes"]] += 1
            need_customer |= g["domain"] == "support"

    # Keep a home for each unfinished depth, including issues waiting for CPU fixture controls.
    gpus = (0, 1, 2, 3) if auxiliary_gpus is None else auxiliary_gpus
    if auxiliary_gpus is None:
        depths = [d if pending[d] else None for d in (1, 2, 3)] + [0 if need_customer else None]
    else:
        depths = sorted(pending) + ([0] if need_customer else [])
        if len(depths) > len(gpus):
            raise ValueError("Each requested depth and the customer need their own GPU")
        depths += [None] * (len(gpus) - len(depths))
    assigned = Counter(depths)
    for slot, depth in enumerate(depths):
        if depth is None:
            depths[slot] = extra_depth(pending, assigned)
            assigned[depths[slot]] += 1

    owners = [stack.enter_context(ExitStack()) for _ in depths]
    customer = "gemma-base"

    def launch(depth, gpu, cancel=None):
        if depth == 0:
            return server(
                oprd100.REFERENCE,
                customer,
                FIRST_PORT,
                str(gpu),
                folder / "customer.log",
                images=False,
                separate_session=auxiliary_gpus is None,
            )
        return student_server(
            checkpoint,
            policy,
            folder,
            depth,
            gpu,
            FIRST_PORT + 1 + gpu,
            cancel=cancel,
            auxiliary=auxiliary_gpus is not None,
        )

    raw = {}
    failed = {}
    with ThreadPoolExecutor(4) as start:
        futures = {
            start.submit(owners[slot].enter_context, launch(depth, gpus[slot])): slot
            for slot, depth in enumerate(depths)
            if depth is not None
        }
        for future in as_completed(futures):
            slot = futures[future]
            try:
                raw[slot] = future.result()
            except Exception as exc:
                failed[slot] = exc
            else:
                print(f"GPU {gpus[slot]} server ready depth={depths[slot]} {raw[slot]}", flush=True)
    for slot, exc in failed.items():
        if not any(depths[live] == depths[slot] for live in raw):
            print(f"GPU {gpus[slot]} required rollout server failed at depth={depths[slot]}: {exc!r}", flush=True)
            raise exc
        print(f"GPU {gpus[slot]} optional rollout replica unavailable: {exc!r}", flush=True)

    customer_url = raw.pop(depths.index(0)) if need_customer else None
    primaries = {depths[slot]: url for slot, url in raw.items()}
    routes, urls = stack.enter_context(route_students(primaries))
    for slot, url in raw.items():
        depth = depths[slot]
        if url != primaries[depth]:
            routes.add(depth, url)
        owners[slot].callback(routes.remove, depth, url)
    students = {d: (actor_alias(policy, d), urls.get(d)) for d in (1, 2, 3)}
    slots = [
        RolloutSlot(
            stack,
            gpus[slot],
            None if slot in failed else depth,
            raw.get(slot),
            owners[slot],
            routes,
            launch,
            failed=slot in failed,
        )
        for slot, depth in enumerate(depths)
    ]

    def rebalance(ready, remaining, support_left):
        # In a small auxiliary tail, all draws already have a serving replica.
        # Keep those engines stable instead of cold-starting a new depth for
        # one or two requests. ExitStack still frees every GPU on round exit.
        if auxiliary_gpus is not None and 0 < sum(remaining.values()) <= len(gpus):
            return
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
    tasksync_min_one_from_round=None,
    verified_swe_only=None,
    reference_source=None,
    guidance_direction=None,
    prefix_reuse="all",
    replay_offload="adaptive",
    app_rollout_workers=DEFAULT_APP_ROLLOUT_WORKERS,
    prioritize_long_two_pass=False,
    swe_rollout_workers=DEFAULT_SWE_ROLLOUT_WORKERS,
    no_swe=False,
    last_pass_backprop=False,
    no_swe_release=None,
    depth_counts=None,
    random_depth_routing=False,
    depth_difficulty_weight=None,
    lr_warmup_updates=None,
    oprd_anneal_updates=None,
    keep_eval_checkpoints=False,
    archive_model_every=None,
    latest_optimizer_only=False,
    skip_intermediate_evals=False,
    evaluation_panel=oprd100.EVAL_PANEL,
    appworld_max_episode_output_tokens=None,
    customer_max_tokens=None,
    telecom_role_guidance=True,
    update_trainer="legacy",
    rollout_queue=None,
    rollout_tail_cutoff=False,
    shared_replay="off",
):
    if shared_replay != "off" and (student_model != oprd100.E4B_INKLING_ARCH_V6_MODEL or not no_swe):
        raise ValueError("Shared replay requires the v6 agent recipe")
    if rollout_tail_cutoff and not no_swe:
        raise ValueError("Rollout tail cutoff requires agent-only training with --no-swe")
    reference_source, guidance_direction = oprd100.resolve_guidance(
        student_model, reference_source, guidance_direction
    )
    depth_counts = oprd100.model_depth_counts(
        student_model, oprd100.resolve_round_size(student_model, problems_per_round), depth_counts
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
        no_swe_release=no_swe_release,
        depth_counts=depth_counts,
        random_depth_routing=random_depth_routing,
        depth_difficulty_weight=depth_difficulty_weight,
        lr_warmup_updates=lr_warmup_updates,
        oprd_anneal_updates=oprd_anneal_updates,
    )
    if not no_swe:
        bind_swe_grading(run_dir)
    initial = oprd100.student_checkpoint(student_model)
    evaluation = {
        "evaluation_panel": evaluation_panel,
        "evaluation_depths": oprd100.evaluation_depths_for_run(depth_counts, student_model=student_model),
    }
    retention = oprd100.checkpoint_retention(run_dir, no_swe=no_swe, **evaluation)
    if keep_eval_checkpoints:
        retention["keep_eval_checkpoints"] = True
    if archive_model_every is not None:
        retention["archive_model_every"] = archive_model_every
    if latest_optimizer_only:
        retention["latest_optimizer_only"] = True
    legacy_customer_max_tokens = SUPPORT_MAX_TOKENS if student_model in oprd100.E4B_MODELS else None
    if customer_max_tokens is None:
        customer_max_tokens = legacy_customer_max_tokens
    runtime, env = training_env()
    release, tasks = None, {}
    while True:
        with checkpoint_run(run_dir, initial, recipe, **retention) as state:
            oprd100.evaluate_if_due(
                run_dir,
                state.update,
                student_model=student_model,
                skip_intermediate_evals=skip_intermediate_evals,
                **evaluation,
            )
            if state.update >= until:
                return
            index, checkpoint = state.next_round, state.student
            oprd100.draw_next(
                state,
                run_dir,
                student_model=student_model,
                problems_per_round=problems_per_round,
                exclude_zero_of_eight=exclude_zero_of_eight,
                **(
                    {"tasksync_min_one_from_round": tasksync_min_one_from_round}
                    if tasksync_min_one_from_round is not None
                    else {}
                ),
                support_role_guidance={
                    domain: SUPPORT_ROLE_GUIDANCE_VERSION if domain != "telecom" or telecom_role_guidance else False
                    for domain in SUPPORT_DOMAINS
                },
                **({"verified_swe_only": verified_swe_only} if verified_swe_only is not None else {}),
                **({"no_swe": True} if no_swe else {}),
                **({"no_swe_release": no_swe_release} if no_swe_release is not None else {}),
                **({"depth_counts": depth_counts} if depth_counts is not None else {}),
                **({"random_depth_routing": True} if random_depth_routing else {}),
                **(
                    {"depth_difficulty_weight": depth_difficulty_weight} if depth_difficulty_weight is not None else {}
                ),
            )
        folder = run_dir / "rounds" / f"round-{index}"
        manifest = json.loads((folder / "round.json").read_bytes())
        if not (folder / "receipts.jsonl").exists():
            round_customer_max_tokens = support_customer_limit_for_round(
                folder, manifest["groups"], customer_max_tokens, legacy_customer_max_tokens
            )
            if manifest["release"] != release:
                release, rows = catalog(manifest["release"])
                tasks = {t["id"]: t for t in rows}
            workers = {"support": 16, "app": app_rollout_workers, "research": 16}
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
                shared = None
                grade = None
                tail = rollout_tail.RolloutTail(folder, manifest, tasks) if rollout_tail_cutoff else None
                if (rollout_queue is not None or tail) and not controls:
                    grade = stack.enter_context(
                        streaming_grades(folder, manifest, tasks, on_scored=tail.scored if tail else None)
                    )
                if rollout_queue is not None:
                    options = rollout_options(
                        folder,
                        manifest,
                        tasks,
                        round_customer_max_tokens,
                        telecom_role_guidance,
                        appworld_max_episode_output_tokens,
                    )
                    shared = stack.enter_context(
                        SharedRound(rollout_queue, folder, checkpoint, manifest, workers, options, grade)
                    )
                students, customer, spare = round_servers(
                    stack, checkpoint, manifest["policy"], folder, manifest, customer_max_tokens=round_customer_max_tokens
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
                    customer_max_tokens=round_customer_max_tokens,
                    telecom_role_guidance=telecom_role_guidance,
                    appworld_max_episode_output_tokens=appworld_max_episode_output_tokens,
                    prioritize_long_two_pass=prioritize_long_two_pass,
                    shared=shared,
                    tail=tail,
                    grade=grade,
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
                cwd=ROOT,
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
                "--evaluation-panel",
                evaluation_panel,
                *(["--skip-intermediate-evals"] if skip_intermediate_evals else []),
                *(["--no-swe"] if no_swe else []),
                *(["--no-swe-release", no_swe_release] if no_swe_release is not None else []),
                *(["--depth-counts", *map(str, depth_counts)] if depth_counts is not None else []),
                *(["--random-depth-routing"] if random_depth_routing else []),
                *(
                    ["--depth-difficulty-weight", str(depth_difficulty_weight)]
                    if depth_difficulty_weight is not None
                    else []
                ),
                *(["--lr-warmup-updates", str(lr_warmup_updates)] if lr_warmup_updates is not None else []),
                *(["--oprd-anneal-updates", str(oprd_anneal_updates)] if oprd_anneal_updates is not None else []),
                *(["--last-pass-backprop"] if last_pass_backprop else []),
                *(["--update-trainer", "halo"] if update_trainer == "halo" else []),
                "update",
                str(index),
                *(["--shared-replay", shared_replay] if shared_replay != "off" else []),
            ],
            cwd=ROOT,
            env=env,
            check=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument(
        "--shared-replay", choices=("off", "verify", "offload", "balanced"), default="off",
        help="Verify compares the last shard. Offload delegates a verified shard. Balanced audits a two-host split first.",
    )
    parser.add_argument(
        "--rollout-tail-cutoff",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=f"After {rollout_tail.GRACE_SECONDS} s with at most {rollout_tail.REMAINING} draws left, "
        "stop one- and two-pass draws across all non-SWE domains if each affected group "
        f"has at least {rollout_tail.MIN_GRADED} valid scores",
    )
    parser.add_argument(
        "--rollout-queue", type=Path, help="Shared directory for one optional auxiliary rollout worker"
    )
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
    parser.add_argument("--no-swe", action="store_true", help="Draw 32 groups across the non-SWE catalog domains")
    parser.add_argument("--no-swe-release", help="Pin a non-SWE catalog by release SHA-256")
    parser.add_argument("--last-pass-backprop", action="store_true", help="Train through the final core visit only")
    parser.add_argument("--reference-source", choices=oprd100.REFERENCE_SOURCES)
    parser.add_argument("--guidance-direction", choices=oprd100.GUIDANCE_DIRECTIONS)
    parser.add_argument("--prefix-reuse", choices=oprd100.PREFIX_REUSE_MODES, default="all")
    parser.add_argument("--replay-offload", choices=oprd100.REPLAY_OFFLOAD_MODES, default="adaptive")
    parser.add_argument(
        "--app-rollout-workers",
        type=int,
        default=DEFAULT_APP_ROLLOUT_WORKERS,
        help="Concurrent App episodes, including TaskSync and AppWorld",
    )
    parser.add_argument(
        "--prioritize-long-two-pass",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Queue TaskSync, AppWorld and airline first in their 2-pass domain queues",
    )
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
    parser.add_argument(
        "--keep-eval-checkpoints",
        action="store_true",
        help="Keep the latest and all evaluation checkpoints, without a separate rolling recovery checkpoint",
    )
    parser.add_argument(
        "--appworld-dev-output-budget",
        dest="appworld_max_episode_output_tokens",
        action="store_const",
        const=APPWORLD_MAX_EPISODE_OUTPUT_TOKENS,
        help="Use the dev v2.0 per-task output budget for official AppWorld training rollouts",
    )
    parser.add_argument(
        "--tau2-dev-customer-output-budget",
        dest="customer_max_tokens",
        action="store_const",
        const=SUPPORT_CUSTOMER_MAX_OUTPUT_TOKENS,
        help="Use the dev v2.0 τ² customer output budget in training rollouts",
    )
    parser.add_argument("--update-trainer", choices=("legacy", "halo"), default="legacy")
    parser.add_argument(
        "--tau2-telecom-role-guidance",
        dest="telecom_role_guidance",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Tell Telecom training agents to ask customers to perform customer-only device actions (default: on)",
    )
    oprd100.add_run_overrides(parser)
    args = parser.parse_args()
    if args.app_rollout_workers < 1:
        parser.error("--app-rollout-workers must be positive")
    if args.no_swe_release == "v2.0":
        from competition.gemma12b.mixed_rl.native_prescreen import resolve_v2_release

        args.no_swe_release = resolve_v2_release(args.run_dir)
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
            no_swe_release=args.no_swe_release,
            depth_counts=args.depth_counts,
            random_depth_routing=args.random_depth_routing,
            depth_difficulty_weight=args.depth_difficulty_weight,
            lr_warmup_updates=args.lr_warmup_updates,
            oprd_anneal_updates=args.oprd_anneal_updates,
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
            tasksync_min_one_from_round=args.tasksync_min_one_from_round,
            verified_swe_only=args.verified_swe_only,
            reference_source=args.reference_source,
            guidance_direction=args.guidance_direction,
            prefix_reuse=args.prefix_reuse,
            replay_offload=args.replay_offload,
            app_rollout_workers=args.app_rollout_workers,
            prioritize_long_two_pass=args.prioritize_long_two_pass,
            swe_rollout_workers=args.swe_rollout_workers,
            no_swe=args.no_swe,
            last_pass_backprop=args.last_pass_backprop,
            no_swe_release=args.no_swe_release,
            depth_counts=args.depth_counts,
            random_depth_routing=args.random_depth_routing,
            depth_difficulty_weight=args.depth_difficulty_weight,
            lr_warmup_updates=args.lr_warmup_updates,
            oprd_anneal_updates=args.oprd_anneal_updates,
            keep_eval_checkpoints=args.keep_eval_checkpoints,
            archive_model_every=args.archive_model_every,
            latest_optimizer_only=args.latest_optimizer_only,
            skip_intermediate_evals=args.skip_intermediate_evals,
            evaluation_panel=args.evaluation_panel,
            appworld_max_episode_output_tokens=args.appworld_max_episode_output_tokens,
            customer_max_tokens=args.customer_max_tokens,
            telecom_role_guidance=args.telecom_role_guidance,
            update_trainer=args.update_trainer,
            rollout_queue=args.rollout_queue,
            rollout_tail_cutoff=args.rollout_tail_cutoff,
            shared_replay=args.shared_replay,
        )
