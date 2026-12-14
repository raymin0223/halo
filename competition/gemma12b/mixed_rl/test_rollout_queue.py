"""Test two independent controllers against one filesystem with CPU-only trajectory generation."""

import hashlib
import json
import multiprocessing
import os
import sys
from collections import Counter
from contextlib import ExitStack, contextmanager, nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import SimpleQueue
from threading import Event, Thread
from types import SimpleNamespace

import pytest

from competition.gemma12b.mixed_rl import online, rewards, rollout_queue, rollout_tail, rollout_worker, tool_rollout
from competition.gemma12b.mixed_rl.oprd_replay import actor_alias, policy_revision, replay_rows
from competition.gemma12b.mixed_rl.pool import atomic, canonical, group_digest, lines, rollout_seeds
from competition.gemma12b.mixed_rl.rollout_queue import (
    SharedRound,
    episode_key,
    fresh,
    is_long,
    queue_lock,
    staging,
    streaming_grades,
)
from competition.gemma12b.mixed_rl.routing import VERSION


@pytest.fixture
def setup(tmp_path):
    folder = tmp_path / "rounds" / "round-0"
    manifest = {
        "phase": "rollout",
        "step": 0,
        "release": "release",
        "policy": "policy",
        "seed": 42,
        "each": 2,
        "verified_only": False,
        "generations": 8,
        "routing": {"version": VERSION},
        "groups": [],
    }
    tasks = {}
    for domain, depth, source in [
        ("app", 1, "awm"),
        ("support", 1, "telecom"),
        ("app", 2, "appworld"),
        ("support", 2, "retail"),
        ("app", 2, "tasksync"),
        ("support", 2, "airline"),
    ]:
        group = {"id": source, "domain": domain, "loop_num_passes": depth, "difficulty": "medium"}
        group["group"] = group_digest(manifest, group)
        group["rollouts"] = rollout_seeds(group["group"], manifest["generations"])
        manifest["groups"].append(group)
        tasks[source] = {"id": source, "domain": domain, "source": source, "subdomain": source}
    atomic(folder / "round.json", canonical(manifest))
    return SimpleNamespace(
        folder=folder,
        manifest=manifest,
        tasks=tasks,
        directory=tmp_path / "queue",
        options=online.rollout_options(folder, manifest, tasks, 8192, True, 80000),
        workers={"app": 4, "support": 4},
    )


def _round(setup, grade=lambda _: None):
    return SharedRound(
        setup.directory, setup.folder, setup.folder / "model", setup.manifest, setup.workers, setup.options, grade
    )


def _ready(setup, shared, *, state="ready", worker="aux"):
    offer = fresh(shared.active)
    work = staging(offer, worker)
    work.mkdir(parents=True, exist_ok=True)
    atomic(
        setup.directory / "worker.json",
        canonical(
            {
                "state": state,
                "worker": worker,
                "ticket": offer["ticket"],
                "depths": [1, 2],
                "keys": list(offer["pending"]),
                "customer": True,
                "capacity": setup.workers,
            }
        ),
    )
    return work


def _enqueue(setup, shared):
    for group, draw in online.build_rollout_order(setup.manifest, setup.tasks, prioritize_long_two_pass=True):
        shared.enqueue(group, draw)


def test_prefers_long_d2_on_both_hosts_and_refills_fast_host(setup):
    local = []
    with _round(setup) as shared:
        _ready(setup, shared)
        _enqueue(setup, shared)
        shared.dispatch(lambda g, r, _: local.append((g, r)), SimpleQueue())
        for entries, parity in ((local, 0), (shared.assigned.values(), 1)):
            assert Counter(g["id"] for g, _ in entries) == {"tasksync": 4, "airline": 4}
            assert all(draw["index"] % 2 == parity for _, draw in entries)
        for group, _ in local:
            shared.local_finished(group)
        shared.dispatch(lambda g, r, _: local.append((g, r)), SimpleQueue())
        assert all(is_long(g) for g, _ in local[8:])
        assert len(local) == 16 and len(shared.assigned) == 8


def test_loading_reserves_half_of_long_draws_only_until_grace_expires(setup, monkeypatch):
    setup.workers = {"app": 24, "support": 24}
    now = 10
    monkeypatch.setattr(rollout_queue, "monotonic", lambda: now)
    with _round(setup) as shared:
        _ready(setup, shared, state="loading")
        _enqueue(setup, shared)
        shared.dispatch(lambda *_: None, SimpleQueue())
        assert len(shared.pending) == 16
        assert all(is_long(g) and r["index"] % 2 == 1 for g, r in shared.pending.values())
        now += rollout_queue.START_GRACE_SECONDS
        shared.dispatch(lambda *_: None, SimpleQueue())
        assert not shared.pending


def test_expired_lease_and_restarted_round_fence_late_results(setup):
    events = SimpleQueue()
    with _round(setup) as shared:
        work = _ready(setup, shared)
        _enqueue(setup, shared)
        shared.dispatch(lambda *_: None, events)
        assignments = set(shared.assigned)
        assert assignments
        path = setup.directory / "worker.json"
        os.utime(path, (1, 1))
        shared.dispatch(lambda *_: None, events)
        assert assignments <= shared.pending.keys()
        assert not shared.assigned
        os.utime(path)
        atomic(work / "progress.json", canonical({"finished": dict.fromkeys(assignments, "ok")}))
        shared.dispatch(lambda *_: None, events)
        assert not shared.assigned and events.empty()
        ticket = shared.offer["ticket"]
    assert not shared.active.exists()
    with _round(setup) as resumed:
        assert ticket != resumed.offer["ticket"]
        _enqueue(setup, resumed)
        resumed.dispatch(lambda *_: None, events)
        assert not resumed.assigned and events.empty()


def test_bad_auxiliary_identity_forces_local_retry(setup):
    with _round(setup) as shared:
        work = _ready(setup, shared)
        _enqueue(setup, shared)
        events = SimpleQueue()
        shared.dispatch(lambda *_: None, events)
        key, (group, draw) = next(iter(shared.assigned.items()))
        relative = f"episodes/{group['group']}/{draw['index']}.json"
        atomic(work / relative, canonical({"policy": "stale-policy"}))
        atomic(work / "progress.json", canonical({"finished": {key: "ok"}}))
        shared.dispatch(lambda *_: None, events)
        assert key in shared.local_only and key in shared.pending
        assert not (setup.folder / relative).exists()
        assert events.empty()


def _install_actor(patch, host):
    def actor(task, student, *args, **kwargs):
        turn = {
            "served_model": student[0],
            "prompt_token_ids": [10],
            "token_ids": [3],
            "token_logprobs": [-0.25],
            "top_k": -1,
            "top_p": 1.0,
            "temperature": 1.0,
            "logprobs_mode": "processed_logprobs",
        }
        if task["domain"] == "support":
            assert kwargs["customer_max_tokens"] == 8192
        if task["id"] == "appworld":
            assert kwargs["appworld_max_episode_output_tokens"] == 80000
        return {"host": host, "assistant_output_tokens": [1], "student_turns": [turn]}

    patch.setattr(tool_rollout, "run_tool_domain", actor)
    patch.setitem(sys.modules, "competition.gemma12b.mixed_rl.support", SimpleNamespace(run_support=actor))


def _fake_students():
    return {d: (actor_alias("policy", d), "local") for d in (1, 2)}


def _run_auxiliary(setup, offer):
    with pytest.MonkeyPatch.context() as patch:
        _install_actor(patch, "aux")
        rollout_worker.run_assignments(
            setup.directory,
            offer,
            "aux",
            setup.manifest,
            setup.manifest["groups"],
            setup.tasks,
            _fake_students(),
            ("gemma-base", "local"),
            lambda *_: None,
            setup.workers,
        )


def test_shared_queue_without_worker_dispatches_all_draws_locally(setup):
    setup.workers = {"app": 24, "support": 24}
    local = []
    with _round(setup) as shared:
        _enqueue(setup, shared)
        shared.dispatch(lambda group, draw, _: local.append(episode_key(group, draw)), SimpleQueue())
        assert len(set(local)) == len(local) == 48
        assert not shared.assigned and not shared.pending


@pytest.mark.parametrize("other", ["airline", "awm", "telecom"])
def test_tail_clock_starts_at_six_for_mixed_agent_sources(setup, other):
    tail = rollout_tail.RolloutTail(setup.folder, setup.manifest, setup.tasks)
    groups = {g["id"]: g for g in setup.manifest["groups"]}
    finished = {"tasksync": 4, "appworld": 6, other: 7}
    for g, r in list(tail.pending.values()):
        if r["index"] < finished.get(g["id"], 8):
            tail.completed(g, r, 1)
            tail.scored((g["group"], r["index"]))
    assert len(tail.pending) == 7 and tail.since is None
    task = groups["tasksync"]
    tail.completed(task, task["rollouts"][4], 10)
    assert len(tail.pending) == 6 and tail.since == 10
    assert not tail.cut(189.999)
    skipped = tail.cut(190)
    assert len(skipped) == 6
    assert skipped[groups[other]["group"], 7]["source"] == other


@pytest.mark.parametrize("depth", [1, 2])
@pytest.mark.parametrize("domain", ["app", "support", "research", "math_science"])
def test_tail_scores_zero_and_skips_timeouts_across_domains(setup, monkeypatch, domain, depth):
    manifest = setup.manifest
    g = {"domain": domain, "id": "test", "difficulty": "medium", "loop_num_passes": depth}
    g["group"] = group_digest(manifest, g)
    g["rollouts"] = rollout_seeds(g["group"], 8)
    manifest["groups"] = [g]
    task = {"domain": domain, "id": "test"}
    tail = rollout_tail.RolloutTail(setup.folder, manifest, {"test": task})
    monkeypatch.setattr(rewards, "score", lambda *_: (0.0, 0.0))
    records = []
    for draw in g["rollouts"][:4]:
        tail.completed(g, draw, 1)
        records.append({**{k: manifest[k] for k in ("policy", "release", "step")}, **g, **draw, "evidence": {}})
    rewards.grade_phase(manifest, [task], records, on_scored=tail.scored)
    skipped = tail.cut(181)
    assert len(skipped) == 4
    result = rewards.grade_phase(manifest, [task], [*records, *skipped.values()])["groups"][0]
    assert result["graded_rollouts"] == 4 and result["status"] == "uniform_reward"
    assert result["outcomes"][4:] == [{"error": "timeout_ungraded"}] * 4


def test_local_support_preserves_customer_and_limit_on_resume(setup, monkeypatch):
    group = next(g for g in setup.manifest["groups"] if g["id"] == "telecom")
    task = setup.tasks["telecom"]
    draw = group["rollouts"][0]
    options = online.episode_options(setup.options, task)
    proof = {
        "model": "gemma-base",
        "finish_reason": "length",
        "max_tokens": 8192,
        "has_text": True,
        "has_tool_calls": False,
    }

    def limit(_, student, customer, *args, **kwargs):
        assert customer == ["gemma-base", "local"]
        assert kwargs["customer_max_tokens"] == 8192
        raise online.support_limits.CustomerLengthLimit(proof)

    class Child:
        returncode = 0

        def communicate(self, payload):
            request = json.loads(payload)
            request["folder"] = Path(request["folder"])
            opts = request.pop("options")
            assert online.collect_staged(**opts, **request) == "limit"

    _install_actor(monkeypatch, "main")
    monkeypatch.setattr(sys.modules["competition.gemma12b.mixed_rl.support"], "run_support", limit)
    monkeypatch.setattr(rollout_tail.subprocess, "Popen", lambda *args, **kwargs: Child())
    tail = rollout_tail.RolloutTail(setup.folder, setup.manifest, setup.tasks)
    with pytest.raises(online.support_limits.CustomerLengthLimit) as caught:
        tail.run_local(group, draw, _fake_students()[1], ("gemma-base", "local"), options)
    assert caught.value.proof == proof and not tail.children
    atomic(
        setup.folder / "episode-errors" / group["group"] / "1.json",
        canonical({"inconclusive_reason": rollout_tail.REASON}),
    )
    assert online.rollout_options(setup.folder, setup.manifest, setup.tasks, 8192, True, 80000) == setup.options


def test_tail_clock_and_per_group_minimum(setup):
    tail = rollout_tail.RolloutTail(setup.folder, setup.manifest, setup.tasks)
    finished = {"tasksync": 6, "appworld": 4}
    for g, r in list(tail.pending.values()):
        if r["index"] >= finished.get(g["id"], 8):
            continue
        tail.completed(g, r, 100)
        if g["id"] != "appworld" or r["index"] < 3:
            tail.scored((g["group"], r["index"]))
    assert len(tail.pending) == 6
    app = next(g for g in setup.manifest["groups"] if g["id"] == "appworld")
    tail.scored((app["group"], 2))  # A duplicate score cannot satisfy the minimum.
    assert not tail.cut(280)
    tail.scored((app["group"], 3))
    assert not tail.cut(279.999)
    skipped = tail.cut(280)
    assert Counter(s["graded_peers"] for s in skipped.values()) == {4: 4, 6: 2}
    report = json.loads((setup.folder / "tail-cutoff.json").read_bytes())
    assert (report["remaining_rollouts"], report["grace_seconds"], report["min_graded_per_group"]) == (6, 180, 4)
    with pytest.raises(ValueError, match="different round"):
        rollout_tail.decision(setup.folder, dict(setup.manifest, policy="new"))


def test_auxiliary_tail_is_fenced_and_never_redispatched_on_resume(setup, monkeypatch):
    monkeypatch.setattr(rollout_tail, "GRACE_SECONDS", 0)
    _install_actor(monkeypatch, "main")
    monkeypatch.setattr(rewards, "score", lambda *_: (0.0, 0.0))
    group = next(g for g in setup.manifest["groups"] if g["id"] == "appworld")
    setup.manifest["groups"] = [group]
    for draw in group["rollouts"][:7]:
        online.collect_one(
            setup.folder,
            setup.manifest,
            group,
            draw,
            setup.tasks["appworld"],
            _fake_students()[2],
            None,
            appworld_max_episode_output_tokens=80000,
        )
    tail = rollout_tail.RolloutTail(setup.folder, setup.manifest, setup.tasks)
    with (
        streaming_grades(setup.folder, setup.manifest, setup.tasks, on_scored=tail.scored) as grade,
        _round(setup, grade) as shared,
    ):
        work = _ready(setup, shared)
        online.collect(
            setup.folder,
            setup.manifest,
            setup.tasks,
            _fake_students(),
            None,
            {},
            workers=setup.workers,
            shared=shared,
            tail=tail,
        )
        state = fresh(shared.active)
        assert not state["pending"] and not state["assigned"] and state["worker"] is None
        key = episode_key(group, group["rollouts"][-1])
        atomic(work / "progress.json", canonical({"finished": {key: "ok"}}))
        events = SimpleQueue()
        shared.dispatch(lambda *_: pytest.fail("Reassigned late episode"), events)
        assert events.empty()
    assert rollout_tail.decision(setup.folder, setup.manifest)[group["group"], 7]["host"] == "auxiliary"
    (setup.folder / "receipts.jsonl").unlink()
    with _round(setup) as shared:
        assert not fresh(shared.active)["pending"]
        online.collect(
            setup.folder,
            setup.manifest,
            setup.tasks,
            _fake_students(),
            None,
            {},
            workers=setup.workers,
            shared=shared,
        )
    records = list(lines(setup.folder / "receipts.jsonl"))
    assert len(records) == 8
    assert [r["index"] for r in records if r.get("inconclusive_reason") == "timeout_ungraded"] == [7]


def test_local_tail_terminates_blocked_request_and_excludes_timeout_from_replay(setup, monkeypatch):
    monkeypatch.setattr(rollout_tail, "GRACE_SECONDS", 0)
    group = next(g for g in setup.manifest["groups"] if g["id"] == "tasksync")
    setup.manifest["groups"] = [group]
    task = setup.tasks["tasksync"]
    fixture = setup.folder / "fixture"
    (fixture / "workspace").mkdir(parents=True)
    (fixture / "initial.db").touch()
    task.update(prompt="Test", fixture=str(fixture))
    _install_actor(monkeypatch, "main")
    for draw in group["rollouts"][:6]:
        online.collect_one(setup.folder, setup.manifest, group, draw, task, _fake_students()[2], None)
    slow = group["rollouts"][7]["seed"]
    slow_seed = int.from_bytes(hashlib.sha256(f"{slow}/0".encode()).digest()[:4], "big")
    connected, disconnected = Event(), Event()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if request["seed"] == slow_seed:
                connected.set()
                self.connection.settimeout(12)
                if self.connection.recv(1) == b"":
                    disconnected.set()
                return
            assert connected.wait(8)
            body = canonical(
                {
                    "model": request["model"],
                    "prompt_token_ids": [10],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "answer"},
                            "finish_reason": "stop",
                            "token_ids": [3],
                            "logprobs": {"content": [{"token": "token_id:3", "logprob": -0.25}]},
                        }
                    ],
                }
            )
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    count = 0

    def score(_, evidence):
        nonlocal count
        if "final_answer" in evidence:
            return 1.0, 1.0
        count += 1
        if count <= 3:
            raise ValueError("Three of six cached receipts are unscorable")
        return 0.0, 0.0

    monkeypatch.setattr(rewards, "score", score)
    tail = rollout_tail.RolloutTail(setup.folder, setup.manifest, setup.tasks)
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            students = {2: (actor_alias("policy", 2), f"http://127.0.0.1:{server.server_port}/v1")}
            with streaming_grades(setup.folder, setup.manifest, setup.tasks, on_scored=tail.scored) as grade:
                online.collect(
                    setup.folder,
                    setup.manifest,
                    setup.tasks,
                    students,
                    None,
                    {},
                    workers=setup.workers,
                    tail=tail,
                    grade=grade,
                )
            assert disconnected.wait(2) and not tail.children
        finally:
            server.shutdown()
            thread.join()
    records = list(lines(setup.folder / "receipts.jsonl"))
    graded = json.loads((setup.folder / "graded.json").read_bytes())
    result = graded["groups"][0]
    assert len(records) == 8 and result["graded_rollouts"] == 4
    assert result["outcomes"][7] == {"error": "timeout_ungraded"}
    rows = replay_rows(setup.manifest, graded, records, require_full_sampling=True)
    assert len(rows) == 4 and all(row.index != 7 for row in rows)
    assert sorted(row.advantage for row in rows) == pytest.approx([-0.25] * 3 + [0.75])


def test_two_process_round_streams_grades_and_replays_every_draw_once(setup, monkeypatch):
    _install_actor(monkeypatch, "main")
    setup.workers = {"app": 12, "support": 12}
    monkeypatch.setattr(rewards, "score", lambda task, ev: (float(ev["host"] == "main"),) * 2)
    with ExitStack() as stack:
        grade = stack.enter_context(streaming_grades(setup.folder, setup.manifest, setup.tasks))
        shared = stack.enter_context(_round(setup, grade))
        _ready(setup, shared)
        process = multiprocessing.get_context("spawn").Process(target=_run_auxiliary, args=(setup, shared.offer))
        process.start()
        try:
            online.collect(
                setup.folder,
                setup.manifest,
                setup.tasks,
                _fake_students(),
                ("gemma-base", "local"),
                {},
                workers=setup.workers,
                shared=shared,
                customer_max_tokens=8192,
            )
            process.join(timeout=5)
            assert process.exitcode == 0
        finally:
            if process.is_alive():
                process.terminate()
                process.join()
    records = list(lines(setup.folder / "receipts.jsonl"))
    assert len(records) == len({episode_key(r, r) for r in records}) == 48
    assert all(r["evidence"]["host"] == ("aux" if r["index"] % 2 else "main") for r in records)
    graded = json.loads((setup.folder / "graded.json").read_bytes())
    assert len(replay_rows(setup.manifest, graded, records, require_full_sampling=True)) == 48


def test_one_gpu_prefers_long_app_two_gpus_can_run_support(setup):
    groups = setup.manifest["groups"]
    keys = {episode_key(g, draw) for g in groups for draw in g["rollouts"]}
    assert {g["id"] for g in rollout_worker.select_work(setup.manifest, keys, 1)} == {"appworld", "tasksync"}
    assert {g["id"] for g in rollout_worker.select_work(setup.manifest, keys, 2)} == {
        "appworld",
        "tasksync",
        "airline",
        "retail",
    }


def test_partial_replica_placement_uses_physical_indices(setup, monkeypatch):
    launched = {}

    @contextmanager
    def fake_server(checkpoint, model, port, devices, logfile, **kwargs):
        launched[devices] = model
        assert not kwargs["separate_session"]
        yield "http://127.0.0.1"

    monkeypatch.setattr(online, "server", fake_server)
    manifest = dict(setup.manifest, groups=[g for g in setup.manifest["groups"] if is_long(g)])
    with ExitStack() as stack:
        online.round_servers(stack, setup.folder, "policy", setup.folder, manifest, auxiliary_gpus=(1, 3))
        assert launched == {"1": "policy-p2", "3": "gemma-base"}


def test_exclusive_role_lock_and_failed_round_cleanup(setup):
    with pytest.raises(BlockingIOError), _round(setup), queue_lock(setup.directory, "main"):
        pytest.fail("Second publisher acquired the queue")
    assert not (setup.directory / "active.json").exists()
    with pytest.raises(RuntimeError, match="aborted"), streaming_grades(setup.folder, setup.manifest, setup.tasks):
        raise RuntimeError("aborted")
    assert not (setup.folder / "graded.json").exists()


def test_auxiliary_reloads_and_checks_every_published_checkpoint(setup, monkeypatch):
    monkeypatch.setattr(rollout_worker.os, "getsid", lambda _: os.getpid())
    monkeypatch.setattr(rollout_worker, "Thread", lambda **kwargs: SimpleNamespace(start=lambda: None))
    monkeypatch.setattr(rollout_worker, "catalog", lambda _: ("release", setup.tasks.values()))
    loaded = []

    def launch(stack, checkpoint, policy, *args, **kwargs):
        loaded.append((checkpoint, policy))
        return {}, None, None

    monkeypatch.setattr(online, "round_servers", launch)
    monkeypatch.setattr(rollout_worker, "run_assignments", lambda *args: None)
    for step in range(2):
        checkpoint = setup.folder / f"update-{step}"
        atomic(checkpoint / "model.safetensors", bytes([step]))
        policy = policy_revision(checkpoint)
        manifest = setup.manifest | {"policy": policy, "step": step}
        for group in manifest["groups"]:
            group["group"] = group_digest(manifest, group)
            group["rollouts"] = rollout_seeds(group["group"], manifest["generations"])
        setup.manifest = manifest
        atomic(setup.folder / "round.json", canonical(manifest))
        with SharedRound(
            setup.directory, setup.folder, checkpoint, manifest, setup.workers, setup.options, None
        ) as shared:
            _ready(setup, shared)
            path = setup.directory / "worker.json"
            atomic(path, canonical(fresh(path) | {"gpus": [0, 1, 2, 3], "parent": os.getpid()}))
            rollout_worker.run_session(setup.directory, "aux")
            assert loaded[-1] == (checkpoint, policy)
            atomic(checkpoint / "model.safetensors", b"changed")
            with pytest.raises(ValueError, match="checkpoint differs"):
                rollout_worker.run_session(setup.directory, "aux")
    assert len(loaded) == 2 and loaded[0][1] != loaded[1][1]


def test_pause_on_retry_prevents_reloading_gpus_but_allows_ticket_change(setup, monkeypatch):
    monkeypatch.setattr(rollout_worker.os, "getsid", lambda _: os.getpid())
    control = setup.directory / "control.json"
    policy = {"mode": "exclusive", "idle_required_seconds": 0, "gpu_memory_utilization": 0.85}
    atomic(control, canonical(policy))
    with _round(setup) as shared:
        _ready(setup, shared)
        assert rollout_worker.admit_session(setup.directory, shared.offer, 42)
        (setup.folder.parent.parent / "pause-on-aux-retry").touch()
        assert rollout_worker.admit_session(setup.directory, shared.offer, 42)
        assert json.loads(control.read_bytes()) == policy
        _ready(setup, shared, worker="retry")
        status = setup.directory / "worker.json"
        atomic(status, canonical(fresh(status) | {"parent": 42}))
        monkeypatch.setattr(rollout_worker, "read_manifest", lambda _: pytest.fail("unexpected session reload"))
        rollout_worker.run_session(setup.directory, "retry")
        assert json.loads(control.read_bytes()) == dict(policy, enabled=False)
    atomic(control, canonical(policy))
    with _round(setup) as shared:
        _ready(setup, shared)
        assert rollout_worker.admit_session(setup.directory, shared.offer, 42)
        assert json.loads(control.read_bytes()) == policy


def test_lost_gpu_admission_ends_only_owned_session(setup, monkeypatch):
    proc = SimpleNamespace(pid=456, poll=lambda: None)
    stopped = []

    def launch(command, **kwargs):
        assert kwargs["start_new_session"]
        assert kwargs["env"]["HALO_EVAL_GPU_MEMORY_UTILIZATION"] == "0.45"
        return proc

    def revoke(gpus, utilization, roots):
        assert (gpus, utilization, roots) == ((1, 3), 0.45, (proc.pid,))
        return False

    monkeypatch.setattr(rollout_worker.subprocess, "Popen", launch)
    monkeypatch.setattr(rollout_worker, "_stop", stopped.append)
    guard = SimpleNamespace(check_active=revoke, reason="external process")
    with _round(setup) as shared:
        rollout_worker.serve_offer(setup.directory, shared.offer, guard, (1, 3), 0.45, Event())
        assert stopped == [proc]
        assert fresh(setup.directory / "worker.json")["state"] == "idle"
        report = next((setup.folder / "auxiliary").glob("*/*/gpu-release.json"))
        assert json.loads(report.read_bytes()) == {"gpus": [1, 3], "reason": "external process"}


def test_no_auxiliary_resumes_from_cached_outputs_and_reaches_update(setup, monkeypatch):
    _install_actor(monkeypatch, "main")
    monkeypatch.setattr(rewards, "score", lambda *_: (1.0, 1.0))
    model = setup.folder / "model"
    state = SimpleNamespace(student=model, next_round=0, update=0)
    monkeypatch.setattr(online, "checkpoint_run", lambda *args, **kwargs: nullcontext(state))
    monkeypatch.setattr(online.oprd100, "draw_next", lambda *args, **kwargs: None)
    monkeypatch.setattr(online.oprd100, "evaluate_if_due", lambda *args, **kwargs: None)
    monkeypatch.setattr(online, "catalog", lambda key: (key, setup.tasks.values()))
    monkeypatch.setattr(online, "round_servers", lambda *a, **kw: (_fake_students(), ("gemma-base", "local"), None))
    cached = setup.manifest["groups"][0]
    path = online.collect_one(
        setup.folder,
        setup.manifest,
        cached,
        cached["rollouts"][0],
        setup.tasks[cached["id"]],
        _fake_students()[1],
        None,
    )
    before = path.stat().st_mtime_ns

    def update(command, **kwargs):
        assert command[2] == "competition.gemma12b.mixed_rl.oprd100"
        assert command[-2:] == ["update", "0"]
        assert not (setup.directory / "active.json").exists()
        assert (setup.folder / "graded.json").exists()
        assert len(list(lines(setup.folder / "receipts.jsonl"))) == 48
        assert path.stat().st_mtime_ns == before
        state.update = 1

    monkeypatch.setattr(online.subprocess, "run", update)
    online.train(
        setup.folder.parent.parent,
        1,
        student_model="e4b-dory",
        no_swe=True,
        rollout_queue=setup.directory,
        customer_max_tokens=8192,
        appworld_max_episode_output_tokens=80000,
    )
    assert state.update == 1
