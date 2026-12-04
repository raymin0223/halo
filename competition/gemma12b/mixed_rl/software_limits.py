"""Bound and verify the resources of a single native SWE grading subprocess."""

import json
import signal
from contextlib import suppress
from pathlib import Path
from unittest.mock import patch


class GradingDeadline(BaseException):
    """Interrupt even native harnesses that catch Exception."""


def bounded_run(grade, pred, row, run_id, *, source_seconds, wall_seconds=300, **kwargs):
    from docker.errors import DockerException  # noqa: PLC0415
    from docker.models.containers import ContainerCollection  # noqa: PLC0415

    expected = {
        "NanoCpus": 2_000_000_000,
        "Memory": 4 * 1024**3,
        "MemorySwap": 4 * 1024**3,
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
            "source_test_script_timeout_seconds": source_seconds,
            "actual_container_limits": configured,
        }
        Path(run_id + "-limits.json").write_text(json.dumps(record, indent=2) + "\n")
