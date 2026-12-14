"""Exercise auxiliary GPU admission and revocation using synthetic nvidia-smi reports."""

import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from competition.gemma12b.mixed_rl import gpu_guard


@pytest.fixture
def node(monkeypatch, tmp_path):
    state = SimpleNamespace(
        now=1.0,
        devices="0, GPU-a, 100000, 0, 100000\n1, GPU-b, 100000, 0, 100000\n",
        apps="",
        control=tmp_path / "control.json",
    )

    def report(command, **kwargs):
        assert command[0] == "nvidia-smi" and kwargs["timeout"] > 0
        if command[1].startswith("--query-gpu="):
            return state.devices
        assert command[1] == "--query-compute-apps=gpu_uuid,pid,used_gpu_memory"
        return state.apps

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(gpu_guard.subprocess, "check_output", report)
    monkeypatch.setattr(gpu_guard, "time", SimpleNamespace(monotonic=lambda: state.now))
    state.guard = gpu_guard.GpuGuard(state.control)
    return state


def test_default_exclusive_requires_continuous_whole_node_idle(node):
    assert node.guard.available()[0] == ()
    node.now += 59
    assert node.guard.available()[0] == ()
    node.apps = "GPU-b, 55, 0"
    node.now += 1
    assert node.guard.available()[0] == ()
    node.apps = ""
    assert node.guard.available()[0] == ()
    node.now += 60
    assert node.guard.available() == ((0, 1), 0.8)
    node.devices = "0, GPU-a, 100000, 0, 100000\n1, GPU-b, 100000, 1, 99999"
    node.control.write_text('{"allowed_gpus": [0], "idle_required_seconds": 0}')
    assert node.guard.available()[0] == ()


def test_idle_gpus_intersects_process_mask_and_operator_allowlist(node, monkeypatch):
    node.control.write_text('{"mode": "idle_gpus", "idle_required_seconds": 0}')
    node.apps = "GPU-a, 44, 50"
    assert node.guard.available()[0] == (1,)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert node.guard.available()[0] == ()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-b")
    assert node.guard.available()[0] == (1,)
    node.control.write_text('{"mode": "idle_gpus", "allowed_gpus": [0], "idle_required_seconds": 0}')
    assert node.guard.available()[0] == ()


def test_exclusive_exempts_only_owned_tree_and_stops_on_foreign_process(node):
    node.control.write_text('{"idle_required_seconds": 0}')
    gpus, utilization = node.guard.available()
    node.apps = f"GPU-a, {os.getpid()}, 78000"
    node.devices = "0, GPU-a, 100000, 78000, 22000\n1, GPU-b, 100000, 0, 100000"
    assert node.guard.check_active(gpus, utilization, (os.getppid(),))
    node.apps += "\nGPU-b, 2147483647, 0"
    assert not node.guard.check_active(gpus, utilization, (os.getppid(),))
    assert "GPU 1" in node.guard.reason


def test_supervisor_pid_translation_requires_same_namespace(node, monkeypatch):
    statuses = {
        "/proc/3005/status": "Name:\tengine\nPPid:\t3004\nNSpid:\t3005\t22\n",
        "/proc/3004/status": "Name:\tworker\nPPid:\t1\nNSpid:\t3004\t21\n",
    }
    node.control.write_text('{"idle_required_seconds": 0}')
    gpus, utilization = node.guard.available()
    node.apps = "GPU-a, 3005, 43000"
    monkeypatch.setattr(Path, "read_text", lambda path: statuses[str(path)])
    monkeypatch.setattr(Path, "samefile", lambda path, target: str(path) == "/proc/3004/ns/pid")
    assert node.guard.check_active(gpus, utilization, (21,))
    monkeypatch.setattr(Path, "samefile", lambda path, target: False)
    assert not node.guard.check_active(gpus, utilization, (21,))


def test_bootstrap_requires_confirmed_owner_after_ambiguous_snapshot(node, monkeypatch):
    node.control.write_text('{"idle_required_seconds": 0}')
    gpus, utilization = node.guard.available()
    node.devices = "0, GPU-a, 100000, 2000, 98000\n1, GPU-b, 100000, 0, 100000"
    node.apps = ""
    monkeypatch.setattr(
        gpu_guard.time,
        "sleep",
        lambda _: setattr(node, "apps", f"GPU-a, {os.getpid()}, 2000"),
        raising=False,
    )
    assert node.guard.check_active(gpus, utilization, (os.getpid(),))
    node.apps = ""
    monkeypatch.setattr(gpu_guard.time, "sleep", lambda _: None)
    assert not node.guard.check_active(gpus, utilization, (os.getpid(),))


def test_gpu_role_change_waits_for_pid_only_for_active_gpus(node, monkeypatch):
    node.control.write_text('{"idle_required_seconds": 0}')
    gpus, utilization = node.guard.available()
    node.devices = "0, GPU-a, 100000, 4, 99996\n1, GPU-b, 100000, 0, 100000"
    waits = []

    def sample(delay):
        waits.append(delay)
        if len(waits) == 3:
            node.apps = f"GPU-a, {os.getpid()}, 4"

    monkeypatch.setattr(gpu_guard.time, "sleep", sample, raising=False)
    assert node.guard.available()[0] == ()
    assert not waits
    assert node.guard.check_active(gpus, utilization, (os.getpid(),))
    assert len(waits) == 3
    node.apps = ""
    waits.clear()

    def foreign_appears(delay):
        waits.append(delay)
        node.apps = "GPU-b, 2147483647, 1"

    monkeypatch.setattr(gpu_guard.time, "sleep", foreign_appears)
    assert not node.guard.check_active(gpus, utilization, (os.getpid(),))
    assert len(waits) == 1 and "GPU 1" in node.guard.reason


def test_replay_driver_reservation_is_limited_to_active_devices_and_startup(node, monkeypatch):
    node.control.write_text('{"idle_required_seconds": 0}')
    _, utilization = node.guard.available()
    monkeypatch.setattr(gpu_guard.time, "sleep", lambda _: None, raising=False)
    node.devices = "0, GPU-a, 100000, 4, 99996\n1, GPU-b, 100000, 0, 100000"
    assert node.guard.available()[0] == ()
    assert node.guard.check_active((0,), utilization, (os.getpid(),), cuda_bootstrap=True)
    assert not node.guard.check_active((0,), utilization, (os.getpid(),))
    assert not node.guard.check_active((1,), utilization, (os.getpid(),), cuda_bootstrap=True)
    node.apps = "GPU-a, 2147483647, 4"
    assert not node.guard.check_active((0,), utilization, (os.getpid(),), cuda_bootstrap=True)
    node.apps = ""
    node.devices = "0, GPU-a, 100000, 5, 99995\n1, GPU-b, 100000, 0, 100000"
    assert not node.guard.check_active((0,), utilization, (os.getpid(),), cuda_bootstrap=True)


def test_another_gpu_busy_during_bootstrap_revokes_immediately(node):
    node.control.write_text('{"idle_required_seconds": 0}')
    gpus, utilization = node.guard.available()
    node.devices = "0, GPU-a, 100000, 2000, 98000\n1, GPU-b, 100000, 0, 100000"
    node.apps = "GPU-b, 2147483647, 0"
    assert not node.guard.check_active(gpus, utilization, (os.getpid(),))
    assert "GPU 1" in node.guard.reason


def test_shared_counts_unknown_pid_and_rechecks_headroom(node):
    node.control.write_text(
        '{"mode": "shared", "gpu_memory_utilization": 0.4, "reserve_mib": 5000, "idle_required_seconds": 0}'
    )
    node.apps = "GPU-a, 2147483647, 55000\nGPU-b, 2147483646, 55001"
    node.devices = "0, GPU-a, 100000, 55000, 45000\n1, GPU-b, 100000, 55001, 44999"
    assert node.guard.available() == ((0,), 0.4)
    node.apps += f"\nGPU-a, {os.getpid()}, 39000"
    node.devices = "0, GPU-a, 100000, 94000, 6000\n1, GPU-b, 100000, 55001, 44999"
    assert node.guard.check_active((0,), 0.4, (os.getpid(),))
    node.devices = "0, GPU-a, 100000, 94000, 4500\n1, GPU-b, 100000, 55001, 44999"
    assert not node.guard.check_active((0,), 0.4, (os.getpid(),))
    node.devices = "0, GPU-a, 100000, 94000, 6000\n1, GPU-b, 100000, 55001, 44999"
    node.apps += "\nGPU-a, 2147483645, 1"
    assert not node.guard.check_active((0,), 0.4, (os.getpid(),))


def test_control_reloaded_and_invalid_changes_fail_closed(node):
    config = {"idle_required_seconds": 0, "poll_interval_seconds": 1}
    node.control.write_text(json.dumps(config))
    gpus, utilization = node.guard.available()
    assert node.guard.poll_interval_seconds == 1
    for change in (
        {"enabled": False},
        {"mode": "disabled"},
        {"allowed_gpus": [1]},
        {"gpu_memory_utilization": 0.5},
        {"allowed_gpus": [True]},
        {"mode": "allow-everything"},
        {"enabled": "false"},
        {"reserve_mib": -100},
    ):
        node.control.write_text(json.dumps(config | change))
        assert not node.guard.check_active(gpus, utilization, ())
    node.control.write_text("{")
    assert not node.guard.available()[0]
    node.control.unlink()
    assert not node.guard.available()[0]
    node.control.write_text(json.dumps(config))
    assert node.guard.available() == (gpus, utilization)


@pytest.mark.parametrize("error", [PermissionError(), subprocess.TimeoutExpired("nvidia-smi", 5)])
def test_unreadable_probe_blocks_admission_and_running_workers(node, monkeypatch, error):
    def failed(*args, **kwargs):
        raise error

    node.control.write_text('{"idle_required_seconds": 0}')
    monkeypatch.setattr(gpu_guard.subprocess, "check_output", failed)
    assert node.guard.available()[0] == ()
    assert not node.guard.check_active((0,), 0.8, ())
    assert "blocked" in node.guard.reason


def test_invalid_inventory_and_inconsistent_process_records_block(node):
    node.control.write_text('{"idle_required_seconds": 0}')
    node.apps = "GPU-x, 10, 1"
    assert not node.guard.available()[0]
    node.apps = ""
    node.devices = "0, GPU-a, 100000, [N/A], 100000"
    assert not node.guard.available()[0]
