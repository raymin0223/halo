"""Check native verifier resource and deadline receipts without launching a container."""

import json
import signal

import pytest

from competition.gemma12b.mixed_rl.software_limits import PATCH_CPUS_ENV, GradingDeadline, bounded_run, patch_cpus


@pytest.mark.parametrize(("cpu_setting", "cpus"), [(None, 2), ("4", 4)])
def test_extended_deadline_keeps_container_limits(tmp_path, monkeypatch, cpu_setting, cpus):
    docker = pytest.importorskip("docker.models.containers")
    monkeypatch.chdir(tmp_path)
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
        bounded_run(grade, {}, {}, "case", source_seconds=360, wall_seconds=420)
    receipt = json.loads((tmp_path / "case-limits.json").read_bytes())
    assert receipt["status"] == "deadline"
    assert (receipt["source_test_script_timeout_seconds"], receipt["whole_case_timeout_seconds"]) == (360, 420)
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
