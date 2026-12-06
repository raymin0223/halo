"""Check native verifier resource and deadline receipts without launching a container."""

import json
import signal

import pytest

from competition.gemma12b.mixed_rl.software_limits import (
    GUEST_CPUS_ENV,
    NATIVE_TEST_SECONDS,
    PATCH_CPUS_ENV,
    PATCH_WORKERS_ENV,
    GradingDeadline,
    bounded_run,
    guest_cpus,
    patch_cpus,
    patch_workers,
)


@pytest.mark.parametrize(("cpu_setting", "guest_setting", "cpus"), [(None, "4", 2), ("4", "4", 4), ("4", "8", 4)])
def test_case_watchdog_keeps_common_test_deadline_and_container_limits(tmp_path, monkeypatch, cpu_setting, guest_setting, cpus):
    docker = pytest.importorskip("docker.models.containers")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(GUEST_CPUS_ENV, guest_setting)
    if cpu_setting is None:
        monkeypatch.delenv(PATCH_CPUS_ENV, raising=False)
    else:
        monkeypatch.setenv(PATCH_CPUS_ENV, cpu_setting)
    removed = []

    class Container:
        def __init__(self, options):
            self.attrs = {
                "HostConfig": {
                    name: options[argument]
                    for name, argument in (
                        ("NanoCpus", "nano_cpus"),
                        ("Memory", "mem_limit"),
                        ("MemorySwap", "memswap_limit"),
                        ("PidsLimit", "pids_limit"),
                        ("NetworkMode", "network_mode"),
                    )
                }
            }

        def reload(self):
            pass

        def remove(self, force=False):
            removed.append(force)

    monkeypatch.setattr(docker.ContainerCollection, "create", lambda collection, **options: Container(options))

    def grade(*_):
        docker.ContainerCollection.create(None)
        signal.raise_signal(signal.SIGALRM)

    with pytest.raises(GradingDeadline):
        bounded_run(grade, {}, {}, "case")
    receipt = json.loads((tmp_path / "case-limits.json").read_bytes())
    assert receipt["status"] == "deadline"
    assert receipt["source_test_script_timeout_seconds"] == NATIVE_TEST_SECONDS == 240
    assert receipt["whole_case_timeout_seconds"] == 300
    assert receipt["actual_container_limits"] == [
        {
            "NanoCpus": cpus * 10**9,
            "Memory": cpus * 2 * 1024**3,
            "MemorySwap": cpus * 2 * 1024**3,
            "PidsLimit": 256,
            "NetworkMode": "none",
        }
    ]
    assert removed == [True]


def test_patch_cpu_setting_must_fit_the_guest(monkeypatch):
    monkeypatch.setenv(PATCH_CPUS_ENV, "8")
    with pytest.raises(ValueError, match=f"{PATCH_CPUS_ENV} must be 2 or 4"):
        patch_cpus()


def test_eight_vcpu_guest_allows_two_four_cpu_patches(monkeypatch):
    monkeypatch.setenv(GUEST_CPUS_ENV, "8")
    monkeypatch.setenv(PATCH_CPUS_ENV, "4")
    monkeypatch.delenv(PATCH_WORKERS_ENV, raising=False)
    assert guest_cpus() == 8
    assert patch_workers(patch_cpus()) == 2

    monkeypatch.setenv(PATCH_WORKERS_ENV, "3")
    with pytest.raises(ValueError, match="between 1 and 2"):
        patch_workers(patch_cpus())

    monkeypatch.setenv(PATCH_CPUS_ENV, "2")
    with pytest.raises(ValueError, match="8-vCPU SWE guest requires"):
        patch_cpus()

    monkeypatch.setenv(GUEST_CPUS_ENV, "16")
    with pytest.raises(ValueError, match=f"{GUEST_CPUS_ENV} must be 4 or 8"):
        guest_cpus()
