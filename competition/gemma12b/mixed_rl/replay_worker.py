"""Dedicated, optional filesystem replay consumer. The training child never calls optimizer.step()."""

import argparse
import json
import logging
import os
import signal
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic
from uuid import uuid4

from competition.gemma12b.mixed_rl import oprd100
from competition.gemma12b.mixed_rl.gpu_guard import GpuGuard
from competition.gemma12b.mixed_rl.oprd_replay import policy_revision, replay_rows
from competition.gemma12b.mixed_rl.pool import ROOT, lines
from competition.gemma12b.mixed_rl.replay_exchange import (
    FILES,
    JOB_NAME,
    OPTIONS,
    compatibility,
    export_shard,
    publish,
    sha256,
)
from competition.gemma12b.mixed_rl.rollout_queue import fresh, queue_lock

logger = logging.getLogger(__name__)


def validate(run, offer):
    models = run / "checkpoints"
    owner = json.loads((models / "owner.json").read_bytes())
    base = oprd100.student_checkpoint(oprd100.E4B_INKLING_ARCH_V6_MODEL).resolve()
    if owner["id"] != offer["owner"] or Path(owner["base"]).resolve() != base:
        raise ValueError("Wrong replay checkpoint owner")
    student = Path(offer["student"]).resolve()
    if student != base and (
        student.parent != models
        or not student.name.startswith("update-")
        or not student.name.removeprefix("update-").isdigit()
    ):
        raise ValueError("Invalid replay student")
    if offer["teacher"] not in (None, str(oprd100.TEACHER.resolve())):
        raise ValueError("Invalid replay teacher")
    if type(offer["round"]) is not int or not 2 <= offer["width"] <= 4:
        raise ValueError("Invalid partition request")
    if offer.get("assignment") not in (None, "calibrate", "balanced"):
        raise ValueError("Unknown replay assignment")
    folder = run / "rounds" / f"round-{offer['round']}"
    if {n: sha256(folder / n) for n in FILES} != offer["inputs"]:
        raise ValueError("Replay receipts changed")
    manifest = json.loads((folder / "round.json").read_bytes())
    if manifest["step"] != offer["round"] or manifest["policy"] != offer["policy"]:
        raise ValueError("Wrong replay round")
    if policy_revision(student) != offer["policy"]:
        raise ValueError("Different replay student weights")
    return student, folder, manifest


def process(run, offer):
    import torch  # noqa: PLC0415
    from transformers import AutoTokenizer  # noqa: PLC0415

    from competition.gemma12b.mixed_rl.halo_round import train_receipt_round  # noqa: PLC0415
    from competition.gemma12b.mixed_rl.oprd_scoring import load_gemma, prepare_student  # noqa: PLC0415

    student_path, folder, manifest = validate(run, offer)
    if offer["compatibility"] != compatibility(bool(offer["teacher"])):
        raise ValueError("Replay code, backend or GPU mismatch")
    rows = replay_rows(
        manifest,
        json.loads((folder / "graded.json").read_bytes()),
        lines(folder / "receipts.jsonl"),
        require_full_sampling=True,
    )
    student = load_gemma(student_path, "cuda:0", frozen=False, full_loop_backprop=True)
    prepare_student(student, full_loop_backprop=True)
    teacher = load_gemma(oprd100.TEACHER, "cuda:1", frozen=True) if offer["teacher"] else None
    replicas = []
    if offer.get("assignment"):
        start = 2 if teacher is not None else 1
        for index in range(start, start + offer["width"] - 1):
            replica = load_gemma(student_path, f"cuda:{index}", frozen=False, full_loop_backprop=True)
            prepare_student(replica, full_loop_backprop=True)
            replicas.append(replica)
    # The trainer needs an optimizer for construction only. No moments are allocated or loaded here.
    optimizer = torch.optim.SGD(student.parameters(), lr=0)
    with TemporaryDirectory() as temp:
        shard, loss, total = train_receipt_round(
            student,
            teacher,
            optimizer,
            rows,
            output_dir=Path(temp),
            processing_class=AutoTokenizer.from_pretrained(student_path, local_files_only=True),
            auxiliary_width=offer["width"],
            auxiliary_assignment=offer.get("assignment"),
            replicas=replicas,
            **{key: offer["options"][key] for key in OPTIONS},
        )
    directory = run / ".shared-replay"
    if fresh(directory / "active.json") == offer:
        export_shard(directory / "jobs" / offer["ticket"], offer["ticket"], shard, loss, total)


def serve(run, directory, offer, stop):
    from competition.gemma12b.mixed_rl.online import training_env  # noqa: PLC0415
    from competition.gemma12b.mixed_rl.rollout_worker import _stop  # noqa: PLC0415

    ticket = offer["ticket"]
    if not JOB_NAME.fullmatch(ticket):
        raise ValueError("Invalid replay ticket")
    work = directory / "jobs" / ticket
    guard = GpuGuard(directory / "control.json")
    gpus, utilization = guard.available()
    need = (offer["width"] if offer.get("assignment") else 1) + int(bool(offer["teacher"]))
    if len(gpus) < need:
        raise RuntimeError(f"Replay GPUs unavailable: {guard.reason}")
    gpus = gpus[:need]
    python, env = training_env()
    env.update(CUDA_VISIBLE_DEVICES=",".join(map(str, gpus)), CUDA_DEVICE_ORDER="PCI_BUS_ID")
    state = {"state": "running", "worker": offer["worker"], "ticket": ticket, "gpus": gpus}
    status = directory / "worker.json"
    publish(status, state)
    with (work / "worker.log").open("wb") as log:
        proc = subprocess.Popen(
            [
                python,
                "-u",
                "-m",
                "competition.gemma12b.mixed_rl.replay_worker",
                "--run-dir",
                str(run),
                "--session",
                ticket,
                "--parent",
                str(os.getpid()),
            ],
            cwd=ROOT,
            env=env,
            start_new_session=True,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    bootstrap_until = monotonic() + 120
    try:
        while not stop.wait(2):
            if fresh(directory / "active.json") != offer:
                return
            if proc.poll() is not None:
                if proc.returncode or not (work / "done.json").exists():
                    logger.error("Replay child failed: %s", (work / "worker.log").read_bytes()[-1500:])
                    raise RuntimeError(f"Replay subprocess exit {proc.returncode}")
                return
            if not guard.check_active(gpus, utilization, (proc.pid,), cuda_bootstrap=monotonic() < bootstrap_until):
                raise RuntimeError(guard.reason)
            publish(status, state)
    finally:
        if proc.poll() is None:
            _stop(proc)


def watch(run, stop, once):
    directory = run / ".shared-replay"
    worker = uuid4().hex
    status = directory / "worker.json"
    with queue_lock(directory, "worker"):
        if not (directory / "control.json").exists():
            publish(directory / "control.json", {"mode": "exclusive", "idle_required_seconds": 0})
        try:
            while not stop.is_set():
                publish(status, {"worker": worker, "state": "ready"})
                offer = fresh(directory / "active.json")
                if offer.get("worker") != worker:
                    stop.wait(1)
                    continue
                logger.info("Replaying round %s, ticket %s", offer["round"], offer["ticket"])
                try:
                    serve(run, directory, offer, stop)
                    # Keep watching the publisher even in one-shot mode until it releases the ticket.
                    while fresh(directory / "active.json").get("ticket") == offer["ticket"] and not stop.wait(1):
                        publish(status, {"worker": worker, "state": "finished", "ticket": offer["ticket"]})
                except Exception as exc:
                    publish(directory / "last-failure.json", {"ticket": offer["ticket"], "reason": str(exc)[:500]})
                    raise
                finally:
                    # Do not automatically retry a failed ticket. Remove any orphan payload if the main host died.
                    if fresh(directory / "active.json").get("ticket") != offer["ticket"] and JOB_NAME.fullmatch(
                        offer["ticket"]
                    ):
                        work = directory / "jobs" / offer["ticket"]
                        try:
                            if not work.is_symlink() and (work / "owner").read_text() == offer["ticket"]:
                                for name in ("gradient.part", "gradient.safetensors"):
                                    (work / name).unlink(missing_ok=True)
                        except FileNotFoundError:
                            pass  # The publisher already released the spool.
                if once:
                    break
        finally:
            status.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--session", help=argparse.SUPPRESS)
    parser.add_argument("--parent", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run = args.run_dir.resolve(strict=True)
    if args.session:
        from competition.gemma12b.mixed_rl.rollout_worker import _watch_parent  # noqa: PLC0415

        if os.getpid() != os.getsid(0) or args.parent != os.getppid():
            raise RuntimeError("Replay child requires an active supervisor")
        Thread(target=_watch_parent, args=(args.parent,), daemon=True).start()
        offer = fresh(run / ".shared-replay/active.json")
        if offer.get("ticket") == args.session:
            process(run, offer)
        return
    if not (run / "checkpoints/owner.json").exists():
        parser.error("Use the existing main v6 run directory")
    stop = Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    watch(run, stop, args.once)


if __name__ == "__main__":
    main()
