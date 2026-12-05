"""Collect resumable local on-policy rounds on four GPUs and publish one Halo update per admitted round."""

# ruff: noqa: PLC0415, T201
import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from pathlib import Path
from queue import SimpleQueue
from tempfile import NamedTemporaryFile, mkdtemp
from threading import Event
from time import monotonic

from competition.gemma12b.agents.serving import route_students, server
from competition.gemma12b.mixed_rl import oprd100, support_limits
from competition.gemma12b.mixed_rl.oprd_checkpoints import checkpoint_run
from competition.gemma12b.mixed_rl.oprd_replay import actor_alias
from competition.gemma12b.mixed_rl.pool import ROOT, atomic, canonical, catalog, verify_group
from competition.gemma12b.mixed_rl.prepare_round import FixtureUnscorable, prepare

HERE = Path(__file__).resolve().parents[1]
FIRST_PORT = 19380


def collect_one(folder, manifest, group, draw, task, student, customer, control=None, guest=None):
    from competition.gemma12b.mixed_rl.support import run_support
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
    proof = support_limits.saved_limit(folder, manifest, group, draw)
    if proof:
        raise support_limits.CustomerLengthLimit(proof)
    if control is not None:
        control.result()
    attempt = Path(mkdtemp(prefix=f"trial-{draw['index']}-", dir=parent)) / "workspace"
    if task["domain"] == "software":
        from competition.gemma12b.mixed_rl.software_rollout import run_software

        evidence = run_software(task, student, draw["seed"], attempt, guest=guest)
    elif task["domain"] == "support":
        evidence = run_support(task, student, customer, draw["seed"], logprobs_mode="processed_logprobs")
    else:
        evidence = run_tool_domain(task, student, draw["seed"], attempt)
    if not evidence["student_turns"] or any(t["served_model"] != student[0] for t in evidence["student_turns"]):
        raise ValueError("No student trajectory from the requested rollout policy")
    atomic(output, canonical({**identity, "evidence": evidence}))
    return output


def collect(folder, manifest, tasks, student, customer, controls, *, workers, spare=None):
    # Independent domain queues keep slow guest preparation out of the other three GPU workloads.
    from competition.gemma12b.mixed_rl.patches import grade_patches
    from competition.gemma12b.mixed_rl.software_rollout import IssueGuest

    outputs = []
    valid = Counter()
    unscorable = set()
    completed = defaultdict(list)
    started = monotonic()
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
            )

        def warm_patch_cache(task, patches):
            guest = guests[task["id"]]
            try:
                grade_patches(task, patches, guest_socket=guest.socket)
            finally:
                guest.close()

        events = SimpleQueue()
        groups = manifest["groups"]
        for group in groups:
            verify_group(manifest, group)
        # Defer unprepared issues outside the actor queues so slow controls never occupy model workers.
        deferred = defaultdict(list)
        total = sum(len(g["rollouts"]) for g in groups)
        support_left = sum(len(g["rollouts"]) for g in groups if g["domain"] == "support")
        ready = Counter()

        def submit(group, draw, needs_model):
            key = group["loop_num_passes"]
            if needs_model:
                ready[key] += 1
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
                cached = cached or bool(support_limits.saved_limit(folder, manifest, group, draw))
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
            if spare is not None and not support_left:
                spare(ready)
            kind, event = events.get()
            if kind == "ready":
                for group, draw in deferred.pop(event):
                    submit_prepared(group, draw, event)
                continue
            group, draw, needs_model, future = event
            if group["domain"] == "support":
                support_left -= 1
            if needs_model:
                ready[group["loop_num_passes"]] -= 1
            try:
                path = future.result()
                outputs.append(path)
                valid[group["group"]] += 1
            except Exception as exc:
                # Preserve seed and successful peer episodes for a retry after the failure is fixed.
                if isinstance(exc, (FixtureUnscorable, support_limits.CustomerLengthLimit)):
                    unscorable.add(group["group"])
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
                        patches = [json.loads(p.read_bytes())["evidence"]["patch"] for p in peers]
                        warming.append(graders.submit(warm_patch_cache, tasks[group["id"]], patches))
                print(
                    f"round {manifest['step']} receipts {len(outputs)}/{total} "
                    f"{group['domain']} depth={group['loop_num_passes']} elapsed={monotonic() - started:.0f}s",
                    flush=True,
                )
        if spare is not None:
            spare(Counter())
        for warm in warming:
            try:
                warm.result()
            except Exception as exc:
                print(f"Native SWE cache warmup failed; the final grader will retry: {exc!r}", flush=True)
    if errors:
        atomic(folder / "collection-errors.json", canonical(errors))
        for domain in workers:
            domain_groups = [g for g in manifest["groups"] if g["domain"] == domain and g["group"] not in unscorable]
            if domain_groups and not any(valid[g["group"]] == len(g["rollouts"]) for g in domain_groups):
                raise RuntimeError(
                    f"No complete {domain} group after infrastructure errors; retained successful episodes for retry"
                )
    with NamedTemporaryFile(dir=folder, delete=False) as stream:
        for path in sorted(outputs):
            with path.open("rb") as source:
                shutil.copyfileobj(source, stream)
            stream.write(b"\n")
    Path(stream.name).replace(folder / "receipts.jsonl")


def training_env():
    env = os.environ.copy()
    runtime = ROOT / "private_record/.venv-b200"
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


class SpareReplica:
    """Recycle the customer's GPU only after its last episode and an equal-depth workload is ready."""

    def __init__(self, stack, owner, routes, factory):
        # This one-thread executor owns every transition of the customer/replica lifecycle.
        self.owner = owner
        self.routes = routes
        self.factory = factory
        self.depth = 0  # The customer owns GPU 3 until support completes.
        self.cancel = Event()
        stack.callback(owner.close)
        self.thread = stack.enter_context(ThreadPoolExecutor(1))
        stack.callback(self.stop_startup)

    def stop_startup(self):
        self.cancel.set()

    def __call__(self, ready):
        if self.depth and ready[self.depth] > 0:
            return
        # Two simultaneous episodes can use two replicas. Deeper calls execute more physical layers.
        depth = max((d for d in ready if ready[d] >= 2), key=lambda d: ready[d] * (d + 1), default=None)
        if depth == self.depth:
            return
        self.depth = depth
        self.cancel.set()
        self.cancel = Event()
        self.thread.submit(self.replace, depth, self.cancel)

    def replace(self, depth, cancel):
        self.owner.close()
        if depth is None or cancel.is_set():
            return
        try:
            url = self.owner.enter_context(self.factory(depth, cancel))
        except CancelledError:
            return
        except Exception as exc:
            print(f"GPU 3 replica startup failed for depth {depth}; primary continues: {exc!r}", flush=True)
            return
        if cancel.is_set():
            self.owner.close()
            return
        self.routes.add(depth, url)
        self.owner.callback(self.routes.remove, depth, url)
        print(f"GPU 3 now serving additional depth-{depth} student at {url}", flush=True)


def round_servers(stack, checkpoint, policy, folder, manifest):
    # The owner stays live until the background lifecycle thread joins at round exit.
    owner = stack.enter_context(ExitStack())
    configs = {
        depth: student_server(checkpoint, policy, folder, depth, depth - 1, FIRST_PORT + depth) for depth in (1, 2, 3)
    }
    need_customer = any(
        not (folder / "episodes" / g["group"] / f"{r['index']}.json").exists()
        and not support_limits.saved_limit(folder, manifest, g, r)
        for g in manifest["groups"]
        if g["domain"] == "support"
        for r in g["rollouts"]
    )
    customer = "gemma-base"
    if need_customer:
        configs[0] = server(oprd100.REFERENCE, customer, FIRST_PORT, "3", folder / "customer.log", images=False)
    raw = {}
    with ThreadPoolExecutor(4) as start:
        futures = {start.submit(cm.__enter__): (key, cm) for key, cm in configs.items()}
        failures = []
        for f in as_completed(futures):
            key, cm = futures[f]
            try:
                raw[key] = f.result()
            except Exception as exc:
                failures.append(exc)
            else:
                (owner if key == 0 else stack).push(cm)
                print(f"server ready depth={key} {raw[key]}", flush=True)
        if failures:
            raise failures[0]
    customer_url = raw.pop(0, None)
    routes, urls = stack.enter_context(route_students(raw))
    students = {d: (actor_alias(policy, d), url) for d, url in urls.items()}

    def duplicate(depth, cancel):
        return student_server(checkpoint, policy, folder, depth, 3, FIRST_PORT + 5, cancel=cancel)

    return students, (customer, customer_url), SpareReplica(stack, owner, routes, duplicate)


def train(run_dir, until):
    runtime, env = training_env()
    release, rows = catalog()
    tasks = {t["id"]: t for t in rows}
    while True:
        with checkpoint_run(run_dir, oprd100.STUDENT, oprd100.RECIPE) as state:
            if state.update >= until:
                return
            index, checkpoint = state.next_round, state.student
            oprd100.draw_next(state, run_dir)
        folder = run_dir / "rounds" / f"round-{index}"
        manifest = json.loads((folder / "round.json").read_bytes())
        if manifest["release"] != release:
            raise ValueError("Round refers to a different task catalog")
        if not (folder / "receipts.jsonl").exists():
            with ThreadPoolExecutor(4) as prep, ExitStack() as stack:
                controls = {
                    g["id"]: prep.submit(prepare, tasks[g["id"]])
                    for g in manifest["groups"]
                    if g["domain"] == "software"
                }
                students, customer, spare = round_servers(stack, checkpoint, manifest["policy"], folder, manifest)
                collect(
                    folder,
                    manifest,
                    tasks,
                    students,
                    customer,
                    controls,
                    workers={"software": 8, "support": 16, "app": 16, "research": 16},
                    spare=spare,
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
            [runtime, "-m", "competition.gemma12b.mixed_rl.oprd100", "--run-dir", run_dir, "update", str(index)],
            cwd=ROOT,
            env=env,
            check=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=oprd100.RUN)
    parser.add_argument("--until-update", type=int, default=100, choices=range(1, 101))
    args = parser.parse_args()
    target = args.run_dir.resolve()
    target.mkdir(exist_ok=True, parents=True)
    with (target / ".online.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(target, args.until_update)
