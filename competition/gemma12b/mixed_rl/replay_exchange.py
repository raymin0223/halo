"""Exchange exactly the final logical replay shard, without changing its reduction order."""

import hashlib
import json
import logging
import math
import os
import re
import shutil
import time
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Thread
from uuid import uuid4

from competition.gemma12b.mixed_rl.pool import canonical, digest
from competition.gemma12b.mixed_rl.rollout_queue import fresh, queue_lock

logger = logging.getLogger(__name__)
FILES = ("round.json", "graded.json", "receipts.jsonl")
RESERVE = 64 * 1024**3
# A worker never receives an executable, argv or an arbitrary output path from the queue.
OPTIONS = (
    "strength",
    "negative_scale",
    "support_top_k",
    "prefix_reuse",
    "chunk_tokens",
    "replay_offload",
)
JOB_NAME = re.compile(r"[a-f0-9]{32}")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def publish(path, data):
    """Never recreate a cancelled ticket's directory from a late writer."""
    tmp = path.with_name(f".{path.name}.{uuid4().hex}")
    try:
        with tmp.open("xb") as stream:
            stream.write(canonical(data))
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def clean_jobs(directory):
    """Called under the unique publisher lock, including after an interrupted update."""
    root = directory / "jobs"
    if root.is_symlink():
        raise ValueError("Refusing a symlinked replay spool")
    root.mkdir(exist_ok=True)
    for path in root.iterdir():
        if (
            JOB_NAME.fullmatch(path.name)
            and not path.is_symlink()
            and (path / "owner").is_file()
            and (path / "owner").read_text() == path.name
        ):
            shutil.rmtree(path)


def job_digest(jobs, total):
    """Bind the exact prefix order, frozen anchors and action-to-turn mapping."""
    h = hashlib.sha256(canonical([total, len(jobs)]))
    for p, anchor in jobs:
        h.update(canonical([anchor, p.loop_num_passes, p.actions, len(p.input_ids)]))
        h.update(p.input_ids.tobytes())
        for t in p.turns:
            h.update(canonical([t.group, t.index, t.advantage, len(t.prompt_token_ids), len(t.token_ids)]))
            h.update(t.token_ids.tobytes())
            h.update(t.token_logprobs.tobytes())
    return h.hexdigest()


def compatibility(guided):
    import torch  # noqa: PLC0415

    here = Path(__file__).parent
    files = (
        "halo_round",
        "oprd",
        "oprd_scoring",
        "oprd_update",
        "oprd_prefix",
        "oprd_prefix_cache",
        "oprd_attention",
        "oprd_replay",
        "replay_exchange",
        "replay_worker",
        "replay_balance",
    )
    return {
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "code": digest(canonical([sha256(here / f"{name}.py") for name in files])),
        "guided": guided,
    }


def make_plan(args, run, manifest, width):
    folder = run / "rounds" / f"round-{manifest['step']}"
    files = (args.round, args.graded, args.receipts)
    if any(path.resolve() != folder / name for path, name in zip(files, FILES, strict=True)):
        raise ValueError("Replay requires the canonical files of one completed round")
    owner = json.loads((run / "checkpoints/owner.json").read_bytes())
    student = args.student.resolve()
    if student != Path(owner["base"]) and student.parent != run / "checkpoints":
        raise ValueError("Unexpected replay student")
    if json.loads((student / "config.json").read_bytes()).get("inkling_arch_version") != "6.0":
        raise ValueError("Shared replay supports the v6 student only")
    guided = bool(args.strength or args.negative_scale)
    return {
        "owner": owner["id"],
        "round": manifest["step"],
        "policy": manifest["policy"],
        "width": width,
        "student": str(student),
        "teacher": str(args.teacher.resolve()) if guided else None,
        "compatibility": compatibility(guided),
        "inputs": {n: sha256(folder / n) for n in FILES},
        "options": {k: getattr(args, k) for k in OPTIONS},
    }


def verification_key(plan):
    """Bind one balanced audit to a run, physical host width and runtime across the OPRD schedule."""
    options = {k: v for k, v in plan["options"].items() if k != "strength"}
    if plan.get("strategy") == "balanced":
        runtime = dict(plan["compatibility"])
        devices = plan["width"] + int(runtime.pop("guided"))
        return digest(canonical(["balanced", plan["owner"], runtime, devices, options, plan["schedule_teacher"]]))
    return digest(
        canonical(
            [
                plan["owner"],
                plan["compatibility"],
                plan["teacher"],
                plan["width"],
                options,
                plan.get("strategy", "last"),
            ]
        )
    )


def verified_layout(path, key, worker):
    """A previous worker session, a stale format or a partial record cannot authorize offload."""
    try:
        record = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return None
    if (
        isinstance(record, dict)
        and record.get("key") == key
        and record.get("worker") == worker
        and record.get("status") == "verified"
        and isinstance(record.get("ticket"), str)
        and JOB_NAME.fullmatch(record["ticket"]) is not None
        and isinstance(record.get("layout"), str)
        and re.fullmatch("[a-f0-9]{64}", record["layout"])
    ):
        return record["layout"]
    return None


def export_shard(work, ticket, shard, loss, total):
    """Publish one lossless tensor file and commit the small receipt last."""
    from safetensors.torch import save_file  # noqa: PLC0415

    named = dict(shard.model.named_parameters())
    nbytes = sum(p.grad.nbytes for p in named.values() if p.grad is not None)
    if not nbytes or shutil.disk_usage(work).free < RESERVE + nbytes:
        raise OSError("Empty gradient or insufficient space for the gradient and checkpoint reserve")
    started = time.monotonic()
    tensors = {name: p.grad.detach().contiguous().cpu() for name, p in named.items() if p.grad is not None}
    tmp = work / "gradient.part"
    path = work / "gradient.safetensors"
    save_file(tensors, tmp, metadata={"ticket": ticket})
    del tensors
    tmp.replace(path)
    frozen = shard.frozen_replay
    result = {
        "ticket": ticket,
        "plan": job_digest(shard.jobs, total),
        "hash": sha256(path),
        "bytes": path.stat().st_size,
        "loss": loss.item(),
        "counts": shard.counts.tolist(),
        "elapsed": shard.elapsed,
        "wave_seconds": shard.wave_seconds,
        "write_seconds": time.monotonic() - started,
        "missing": sorted(name for name, p in named.items() if p.grad is None),
        "memory": {
            name: getattr(shard.memory, name) for name in ("resident", "offloaded", "forward_ooms", "shard_ooms")
        },
        "teacher": {name: getattr(frozen, name) for name in ("forward_calls", "input_tokens", "cache_hits")}
        if frozen is not None
        else {},
    }
    publish(work / "done.json", result)
    return result


def import_shard(work, ticket, shard, total, *, local_loss=None, report=None, expected_layout=None):
    """Read and validate the whole shard before exposing any gradient to the reduction."""
    import torch  # noqa: PLC0415
    from safetensors import safe_open  # noqa: PLC0415

    path = work / "gradient.safetensors"
    result = json.loads((work / "done.json").read_bytes())
    if result["ticket"] != ticket or result["plan"] != job_digest(shard.jobs, total):
        raise ValueError("Stale result or different replay partition")
    if path.is_symlink() or result["bytes"] != path.stat().st_size or result["hash"] != sha256(path):
        raise ValueError("Incomplete or corrupt gradient file")
    if (
        not math.isfinite(result["loss"])
        or len(result["counts"]) != 2
        or any(type(n) is not int or not 0 <= n <= total for n in result["counts"])
    ):
        raise ValueError("Invalid remote statistics")
    named = dict(shard.model.named_parameters())
    verify = local_loss is not None
    errors = []
    if verify and (local_loss.item() != result["loss"] or shard.counts.tolist() != result["counts"]):
        errors.append("shard loss or clipping counts")
    received = {}
    with safe_open(path, framework="pt", device="cpu") as tensors:
        names = set(tensors.keys())
        if (tensors.metadata() or {}).get("ticket") != ticket or not names or not names <= named.keys():
            raise ValueError("Unexpected gradient names or ticket")
        if sorted(named.keys() - names) != result["missing"]:
            raise ValueError("Missing gradient tensors")
        layout = digest(canonical([(n, list(p.shape), str(p.dtype)) for n, p in named.items() if n in names]))
        if not verify and layout != expected_layout:
            raise ValueError("Gradient layout differs from the verified replica")
        for name, param in named.items():
            if verify and (param.grad is not None) != (name in names):
                raise ValueError(f"Different unused parameter: {name}")
            if name not in names:
                continue
            value = tensors.get_tensor(name)
            if value.shape != param.shape or value.dtype != param.dtype:
                raise ValueError(f"Different shape or dtype: {name}")
            if verify:
                if not torch.isfinite(value).all().item():
                    raise ValueError(f"Non-finite gradient: {name}")
                a = param.grad.detach().contiguous().cpu().reshape(-1).view(torch.uint8)
                if not torch.equal(a, value.reshape(-1).view(torch.uint8)):
                    errors.append(name)
            else:
                received[name] = value.to(param.device, copy=True)
                for chunk in received[name].view(-1).split(2**24):
                    if not torch.isfinite(chunk).all().item():
                        raise ValueError(f"Non-finite gradient: {name}")
    if verify and report is not None:
        report.update(layout=layout, compared_tensors=len(names), differences=len(errors))
    if errors:
        raise ValueError(f"Replay mismatch ({len(errors)} differences), first: {errors[0]}")
    if not verify:
        counts = shard.counts.new_tensor(result["counts"])
        loss = torch.tensor(result["loss"], device=shard.model.device)
        for key in ("resident", "offloaded", "forward_ooms", "shard_ooms"):
            setattr(shard.memory, key, result["memory"][key])
        if shard.frozen_replay is not None:
            for key in ("forward_calls", "input_tokens", "cache_hits"):
                setattr(shard.frozen_replay, key, result["teacher"][key])
        shard.elapsed = result["elapsed"]
        shard.counts.copy_(counts)
        for name, param in named.items():
            param.grad = received.get(name)
        return loss
    return local_loss


class Exchange:
    def __init__(self, directory, offer, mode):
        self.directory = directory
        self.offer = offer
        self.mode = mode
        self.work = directory / "jobs" / offer["ticket"]
        self.report = {"mode": mode, "ticket": offer["ticket"], "status": "unused"}

    def wait(self, timeout):
        deadline = time.monotonic() + timeout
        while not (self.work / "done.json").exists():
            status = fresh(self.directory / "worker.json")
            if status.get("ticket") != self.offer["ticket"] or status.get("state") != "running":
                raise RuntimeError("Lost replay worker")
            if time.monotonic() >= deadline:
                raise TimeoutError("Replay result deadline expired")
            time.sleep(0.5)

    def consume(self, shard, total, local_loss):
        start = time.monotonic()
        try:
            self.wait(180 if local_loss is not None or self.mode == "calibrate" else self.offer["timeout"])
            read_start = time.monotonic()
            result = json.loads((self.work / "done.json").read_bytes())
            if result.get("ticket") != self.offer["ticket"]:
                raise ValueError("Stale result ticket")
            self.report.update(
                bytes=result["bytes"],
                worker_seconds=result["elapsed"],
                wave_seconds=result.get("wave_seconds"),
                write_seconds=result["write_seconds"],
                wait_seconds=read_start - start,
            )
            try:
                loss = import_shard(
                    self.work,
                    self.offer["ticket"],
                    shard,
                    total,
                    local_loss=local_loss,
                    report=self.report,
                    expected_layout=self.offer.get("layout"),
                )
            finally:
                self.report["read_seconds"] = time.monotonic() - read_start
            self.report["status"] = "verified" if local_loss is not None else "offloaded"
            return loss
        finally:
            # The completion file was committed only after closing the entire tensor file.
            (self.work / "gradient.safetensors").unlink(missing_ok=True)


@contextmanager
def exchange(args, manifest, width):
    """One publisher, one in-flight file. A disabled or absent peer needs no wait."""
    run = args.round.resolve().parents[2]
    directory = run / ".shared-replay"
    mode = args.shared_replay
    with queue_lock(directory, "publisher"):
        active = directory / "active.json"
        active.unlink(missing_ok=True)
        clean_jobs(directory)
        worker = fresh(directory / "worker.json")
        if worker.get("state") != "ready":
            logger.warning("Replay worker unavailable. Using all original local shards.")
            yield None
            return
        plan = make_plan(args, run, manifest, width)
        if mode == "balanced":
            plan["strategy"] = "balanced"
            plan["schedule_teacher"] = str(args.teacher.resolve()) if args.teacher is not None else None
        key = verification_key(plan)
        proof = directory / f"verified-{key}.json"
        rejected = directory / f"rejected-{key}.json"
        layout = verified_layout(proof, key, worker["worker"])
        if mode == "balanced" and rejected.exists() and rejected.read_bytes() == canonical(worker["worker"]):
            logger.warning("Balanced placement was rejected for this session. Keeping the original local update.")
            yield None
            return
        if mode == "balanced" and not layout:
            mode = "calibrate"
        if mode == "offload" and not layout:
            logger.warning("Unverified replay placement. Comparing against the local replica first.")
            mode = "verify"
        ticket = uuid4().hex
        offer = dict(
            plan,
            ticket=ticket,
            worker=worker["worker"],
            timeout=1200,
            layout=layout,
            assignment=mode if mode in ("calibrate", "balanced") else None,
        )
        remote = Exchange(directory, offer, mode)
        remote.report["requested_mode"] = args.shared_replay
        remote.work.mkdir()
        (remote.work / "owner").write_text(ticket)
        stop = Event()

        def heartbeat():
            while not stop.wait(5):
                try:
                    os.utime(active)
                except OSError:
                    return

        thread = Thread(target=heartbeat, daemon=True)
        completed = False
        try:
            publish(active, offer)
            thread.start()
            yield remote
            completed = True
        finally:
            stop.set()
            if thread.ident is not None:
                thread.join()
            active.unlink(missing_ok=True)
            shutil.rmtree(remote.work)
            if completed and remote.report["status"] in ("verified", "calibrated"):
                publish(
                    proof,
                    {
                        "key": key,
                        "ticket": ticket,
                        "worker": worker["worker"],
                        "status": "verified",
                        "method": remote.report["status"],
                        "layout": remote.report["layout"],
                        "round": manifest["step"],
                        "policy": manifest["policy"],
                    },
                )
            elif not completed or mode in ("verify", "calibrate") or remote.report["status"] == "local_fallback":
                proof.unlink(missing_ok=True)
                if mode in ("calibrate", "balanced"):
                    publish(rejected, worker["worker"])
            publish(args.round.parent / "shared-replay.json", remote.report)
            logger.info("Shared replay %s", remote.report)
