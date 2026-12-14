"""Admit and monitor auxiliary rollout GPUs without starting a CUDA context."""

import json
import math
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GpuPolicy:
    enabled: bool = True
    mode: str = "exclusive"
    allowed_gpus: list[int] | None = None
    gpu_memory_utilization: float = 0.8
    reserve_mib: int = 4096
    idle_required_seconds: float = 60
    poll_interval_seconds: float = 3
    release_when_idle: bool = True

    def __post_init__(self):
        if type(self.enabled) is not bool or self.release_when_idle is not True:
            raise ValueError("enabled must be boolean and release_when_idle must be true")
        if self.mode not in ("disabled", "exclusive", "idle_gpus", "shared"):
            raise ValueError(f"Invalid GPU mode: {self.mode}")
        ids = self.allowed_gpus
        if ids is not None and (
            not isinstance(ids, list) or any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != len(ids)
        ):
            raise ValueError("allowed_gpus must list distinct non-negative GPU indices")
        for value in (self.idle_required_seconds, self.poll_interval_seconds, self.gpu_memory_utilization):
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("GPU timing and utilization must be finite numbers")
        if self.idle_required_seconds < 0 or not 0 < self.poll_interval_seconds <= 30:
            raise ValueError("Expected idle_required_seconds >= 0 and poll_interval_seconds in (0, 30]")
        if not 0 < self.gpu_memory_utilization < 1 or type(self.reserve_mib) is not int or self.reserve_mib < 0:
            raise ValueError("Expected gpu_memory_utilization in (0, 1) and non-negative reserve_mib")


def _query(fields):
    report = subprocess.check_output(
        ["nvidia-smi", f"--query-{fields}", "--format=csv,noheader,nounits"], text=True, timeout=5
    )
    return [line.split(",") for line in report.splitlines() if line.strip()]


def _owned(pid, roots):
    # vLLM starts fresh sessions. Follow PPid in the procfs view, where a supervisor
    # in our namespace may have an outer PID and a different innermost NSpid.
    while roots and pid > 1:
        proc = Path(f"/proc/{pid}")
        try:
            status = (proc / "status").read_text()
            namespace_pids = status.partition("\nNSpid:")[2].partition("\n")[0].split()
            if namespace_pids and int(namespace_pids[-1]) in roots and (proc / "ns/pid").samefile("/proc/self/ns/pid"):
                return True
        except FileNotFoundError:
            return False
        pid = int(status.partition("\nPPid:")[2].partition("\n")[0])
    return False


def _eligible(policy, roots, active, *, retries=4, cuda_bootstrap=False):
    devices = {}
    for index, uuid, total, used, free in _query("gpu=index,uuid,memory.total,memory.used,memory.free"):
        index, uuid = int(index), uuid.strip()
        total, used, free = int(total), int(used), int(free)
        if not uuid.startswith("GPU-") or index < 0 or uuid in devices:
            raise ValueError("Unrecognized or duplicate GPU identity")
        if total <= 0 or min(used, free) < 0 or max(used, free) > total:
            raise ValueError(f"Invalid memory report for GPU {index}")
        devices[uuid] = (index, total, used, free)
    if not devices or len({gpu[0] for gpu in devices.values()}) != len(devices):
        raise ValueError("Missing or duplicate GPU indices")

    owned_mib = {}
    foreign_mib = {}
    for uuid, pid, memory in _query("compute-apps=gpu_uuid,pid,used_gpu_memory"):
        uuid, pid, memory = uuid.strip(), int(pid), int(memory)
        if uuid not in devices or pid <= 0 or memory < 0:
            raise ValueError("Unrecognized compute process")
        owned = _owned(pid, roots)
        index = devices[uuid][0]
        if not owned and (policy.mode == "exclusive" or (policy.mode == "idle_gpus" and index in active)):
            raise ValueError(f"GPU {index} has an external or unverifiable compute process {pid}")
        usage = owned_mib if owned else foreign_mib
        usage[uuid] = usage.get(uuid, 0) + memory

    # During replay startup the driver can reserve 4 MiB per visible GPU before CUDA
    # registers a compute PID. Never exempt an actual foreign PID or a new admission.
    def unattributed(uuid, index, used):
        initializing = cuda_bootstrap and index in active and used == 4
        return used and uuid not in owned_mib and not initializing

    # During a role change, NVML can show memory before reporting its CUDA PID.
    # Only resample unattributed memory on an already-admitted GPU. Each sample
    # still checks every GPU for foreign PIDs before it can retry.
    if retries and any(
        index in active and unattributed(uuid, index, used) and uuid not in foreign_mib
        for uuid, (index, _, used, _) in devices.items()
    ):
        time.sleep(0.5)
        return _eligible(policy, roots, active, retries=retries - 1, cuda_bootstrap=cuda_bootstrap)

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    ids = {part.strip() for part in visible.split(",")} if visible is not None else None
    available = []
    for uuid, (index, total, used, free) in devices.items():
        busy = uuid in foreign_mib or unattributed(uuid, index, used)
        if busy and policy.mode == "exclusive":
            raise ValueError(f"GPU {index} has external or unattributed usage ({used} MiB)")
        if ids is not None and str(index) not in ids and uuid not in ids:
            continue
        if policy.allowed_gpus is not None and index not in policy.allowed_gpus:
            continue
        if busy and policy.mode != "shared":
            continue
        # Count unknown PIDs against the budget, including PIDs outside our namespace.
        external = max(used - owned_mib.get(uuid, 0), foreign_mib.get(uuid, 0))
        budget = math.ceil(total * policy.gpu_memory_utilization)
        if (
            free >= policy.reserve_mib
            and min(total - external, free + owned_mib.get(uuid, 0)) >= budget + policy.reserve_mib
        ):
            available.append(index)
    return tuple(sorted(available))


class GpuGuard:
    """Read the hot control file on each poll. Any failed observation revokes admission."""

    def __init__(self, path):
        self.path = Path(path)
        self.reason = "waiting for first GPU poll"
        self._policy = GpuPolicy()
        self._saw_control = False
        self._idle_since = {}

    @property
    def poll_interval_seconds(self):
        return self._policy.poll_interval_seconds

    def available(self):
        """Return eligible physical GPU indices and the per-replica utilization target."""
        candidates = self._poll(())
        now = time.monotonic()
        self._idle_since = {i: self._idle_since.get(i, now) for i in candidates}
        ready = tuple(i for i, since in self._idle_since.items() if now - since >= self._policy.idle_required_seconds)
        if candidates:
            self.reason = "ready" if ready else "waiting for continuous GPU availability"
        return ready, self._policy.gpu_memory_utilization

    def check_active(self, gpus, utilization, own_pids, *, cuda_bootstrap=False):
        """The worker supervisor PIDs must be dedicated to this worker's subprocess tree."""
        self._idle_since.clear()
        candidates = self._poll(own_pids, gpus, cuda_bootstrap=cuda_bootstrap)
        if not candidates:
            return False
        if utilization != self._policy.gpu_memory_utilization or not gpus or not set(gpus) <= set(candidates):
            self.reason = "active GPU allocation no longer permitted"
            return False
        self.reason = "active"
        return True

    def _poll(self, roots, active=(), *, cuda_bootstrap=False):
        try:
            try:
                data = self.path.read_bytes()
            except FileNotFoundError:
                if self._saw_control:
                    raise
                policy = GpuPolicy()
            else:
                self._saw_control = True
                policy = GpuPolicy(**json.loads(data))
            if policy != self._policy:
                self._idle_since.clear()
                self._policy = policy
            if not policy.enabled or policy.mode == "disabled":
                self.reason = "disabled"
                return ()
            candidates = _eligible(policy, roots, active, cuda_bootstrap=cuda_bootstrap)
            if not candidates:
                self.reason = "no eligible GPUs within the configured memory budget"
            return candidates
        except (OSError, ValueError, TypeError, OverflowError, subprocess.SubprocessError) as exc:
            self.reason = f"GPU admission blocked: {exc}"
            return ()
