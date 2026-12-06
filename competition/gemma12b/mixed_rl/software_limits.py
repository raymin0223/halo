"""Bound and verify the resources of a single native SWE grading subprocess."""

import json
import os
import signal
from contextlib import suppress
from pathlib import Path
from unittest.mock import patch

PATCH_CPUS_ENV = "HALO_SWE_PATCH_CPUS"
PATCH_WORKERS_ENV = "HALO_SWE_PATCH_WORKERS"
GUEST_CPUS_ENV = "HALO_SWE_GUEST_CPUS"
NATIVE_TEST_SECONDS = 240
MODIN_PATCH_CPUS_SETUP = "stock-modin-patch-cpus-v2"


def guest_cpus():
    value = os.environ.get(GUEST_CPUS_ENV, "4")
    if value not in ("4", "8"):
        raise ValueError(f"{GUEST_CPUS_ENV} must be 4 or 8")
    return int(value)


def patch_cpus():
    value = os.environ.get(PATCH_CPUS_ENV, "2")
    if value not in ("2", "4"):
        raise ValueError(f"{PATCH_CPUS_ENV} must be 2 or 4")
    if guest_cpus() == 8 and value != "4":
        raise ValueError(f"An 8-vCPU SWE guest requires {PATCH_CPUS_ENV}=4")
    return int(value)


def modin_patch_environment(image_env):
    """Give Ray the patch's CPU allocation and preserve the stock partition count."""
    return {
        "MODIN_CPUS": str(patch_cpus()),
        "MODIN_NPARTITIONS": image_env.get("MODIN_NPARTITIONS", str(guest_cpus())),
    }


def patch_memory_gib(cpus):
    return cpus * 2


def patch_workers(cpus):
    maximum = guest_cpus() // cpus
    workers = int(os.environ.get(PATCH_WORKERS_ENV) or maximum)
    if not 1 <= workers <= maximum:
        raise ValueError(f"{PATCH_WORKERS_ENV} must be between 1 and {maximum} with {cpus} CPUs per patch")
    return workers


class GradingDeadline(BaseException):
    """Interrupt even native harnesses that catch Exception."""


def bounded_run(grade, pred, row, run_id, *, wall_seconds=300, **kwargs):
    from docker.errors import DockerException  # noqa: PLC0415
    from docker.models.containers import ContainerCollection  # noqa: PLC0415

    cpus = patch_cpus()
    memory = patch_memory_gib(cpus) * 1024**3
    expected = {
        "NanoCpus": cpus * 10**9,
        "Memory": memory,
        "MemorySwap": memory,
        "PidsLimit": 256,
        "NetworkMode": "none",
    }
    original = ContainerCollection.create
    containers, configured = [], []

    def create(collection, *args, **options):
        options.update(
            nano_cpus=expected["NanoCpus"],
            mem_limit=expected["Memory"],
            memswap_limit=expected["MemorySwap"],
            pids_limit=expected["PidsLimit"],
            network_mode=expected["NetworkMode"],
        )
        container = original(collection, *args, **options)
        containers.append(container)
        container.reload()
        actual = {k: container.attrs["HostConfig"][k] for k in expected}
        if actual != expected:
            container.remove(force=True)
            raise RuntimeError("The grading container lacks its required resource limits")
        configured.append(actual)
        return container

    def deadline(*_):
        raise GradingDeadline(f"Case exceeded its {wall_seconds} s external wall limit")

    previous = signal.signal(signal.SIGALRM, deadline)
    timer = signal.setitimer(signal.ITIMER_REAL, wall_seconds)
    status = "complete"
    try:
        with patch.object(ContainerCollection, "create", create):
            return grade(pred, row, run_id, **kwargs)
    except GradingDeadline:
        status = "deadline"
        for container in containers:
            with suppress(DockerException):
                container.remove(force=True)
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, *timer)
        signal.signal(signal.SIGALRM, previous)
        record = {
            "status": status,
            "whole_case_timeout_seconds": wall_seconds,
            "source_test_script_timeout_seconds": NATIVE_TEST_SECONDS,
            "actual_container_limits": configured,
        }
        Path(run_id + "-limits.json").write_text(json.dumps(record, indent=2) + "\n")
