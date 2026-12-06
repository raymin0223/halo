"""Exercise the shell launcher's shared CPU reservations without starting QEMU."""

import fcntl
import hashlib
import json
import os
import subprocess
import time
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory


def test_larger_guest_reserves_two_shared_cpu_slots_and_releases_them():
    # The NHN container mounts /tmp without execute permission.
    with TemporaryDirectory(prefix=".test-swe-worker-", dir=Path(__file__).resolve().parents[3]) as name:
        check_guest_reservations(Path(name))


def check_guest_reservations(root):
    phase = root / "private_record/phase1"
    vm = phase / "swe-vm"
    fixture = phase / "jobs/smith-prettytable-grader-20261204"
    slots = phase / "mixed-rl/software/worker-slots"
    qemu_log = root / "qemu.log"
    worker = Path(__file__).with_name("software_worker.sh")
    issue = "prettytable__prettytable.ca90b055.fixture"

    def executable(path, body):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)
        path.chmod(0o755)

    executable(
        vm / "qemu-root/usr/bin/qemu-system-x86_64",
        "#!/bin/bash\n"
        "for fd in {4..9}; do [[ ! -e /proc/$$/fd/$fd ]] || exit 1; done\n"
        'printf "%s\\n" "$*" >> "$HALO_SWE_TEST_QEMU_LOG"\n',
    )
    executable(vm / "qemu-root/usr/bin/qemu-img", "#!/bin/bash\nexit 0\n")
    executable(
        root / "bin/ssh",
        "#!/usr/bin/env python3\n"
        "import os, socket, sys\n"
        "if '-L' in sys.argv:\n"
        "    assert all(not os.path.exists(f'/proc/self/fd/{fd}') for fd in range(4, 10))\n"
        "    with socket.socket(socket.AF_UNIX) as listener:\n"
        "        listener.bind(sys.argv[sys.argv.index('-L') + 1].split(':', 1)[0])\n",
    )
    executable(
        root / "private_record/.venv-swe/bin/python",
        "#!/usr/bin/env python3\nimport json, os\n"
        "print(json.dumps([os.environ['HALO_SWE_GUEST_CPUS'], os.environ['HALO_SWE_PATCH_CPUS']]))\n",
    )
    (vm / "grading-overlay.qcow2").touch()
    (vm / "noble-server-cloudimg-amd64.img").touch()
    fixture.mkdir(parents=True)
    (fixture / "prettytable.tar").touch()
    slots.mkdir(parents=True)

    base_env = {
        **os.environ,
        "PATH": f"{root / 'bin'}:{os.environ['PATH']}",
        "HALO_SWE_CHECKOUT": str(root),
        "HALO_SWE_TEST_QEMU_LOG": str(qemu_log),
    }
    base_env.pop("HALO_SWE_LAUNCH_COPY", None)
    base_env.pop("HALO_SWE_SLOT_DIR", None)

    def launch(guests, cpu_count, *, expect_success=True, slot_dir=None, scratch=None):
        ready = root / f"socket-{time.monotonic_ns()}"
        command = ["bash", str(worker), "--instance", issue, "--actor-socket", str(ready)]
        env = {**base_env, "HALO_SWE_GUEST_CPUS": str(cpu_count)}
        if slot_dir is not None:
            env["HALO_SWE_SLOT_DIR"] = str(slot_dir)
        if scratch is not None:
            env["TMPDIR"] = str(scratch)
        if not expect_success:
            result = subprocess.run(command, env=env, capture_output=True, timeout=5, check=False)
            assert result.returncode == 75, result.stderr.decode()
            return None
        process = subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        guests.callback(stop, process)
        deadline = time.monotonic() + 5
        while not ready.exists():
            assert process.poll() is None, process.stderr.read()
            assert time.monotonic() < deadline, "SWE mock guest did not publish its socket"
            time.sleep(0.01)
        return process, ready.read_text().strip()

    def stop(process):
        if process.poll() is None:
            _, diagnostic = process.communicate(timeout=5)
            assert process.returncode == 0, diagnostic

    with ExitStack() as guests:
        for slot in (1, 3, 5, 7):
            lock = guests.enter_context((slots / f"{slot}.lock").open("a+"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

        first, socket_path = launch(guests, 8)
        launch(guests, 8)
        launch(guests, 4, expect_success=False)
        attempted = ["bash", str(worker), "--reuse-guest", socket_path, "--instance", issue, "--batch", "batch.jsonl"]
        wrong_size = subprocess.run(
            attempted, env={**base_env, "HALO_SWE_GUEST_CPUS": "4"}, capture_output=True, timeout=5, check=False
        )
        assert wrong_size.returncode == 75
        forwarded = subprocess.check_output(
            attempted, env={**base_env, "HALO_SWE_GUEST_CPUS": "8", "HALO_SWE_PATCH_CPUS": "4"}, timeout=5
        )
        assert json.loads(forwarded) == ["8", "4"]

        stop(first)
        launch(guests, 4)
        launch(guests, 8, expect_success=False)
        launch(guests, 4)
        launch(guests, 4, expect_success=False)
        local_slots = root / "host-slots"
        scratch = root / "scratch"
        scratch.mkdir()
        _, socket_path = launch(guests, 4, slot_dir=local_slots, scratch=scratch)
        assert (local_slots / "0.lock").is_file()
        (overlay_dir,) = scratch.iterdir()
        assert overlay_dir.is_dir()
        assert Path(socket_path).parent.parent == Path("/tmp")

    lines = qemu_log.read_text().splitlines()
    assert f"file={overlay_dir / 'guest.qcow2'},format=qcow2" in lines[-1]
    assert not overlay_dir.exists()
    assert ["-smp 8 -m 24G" in line for line in lines] == [True, True, False, False, False]
    assert ["-smp 4 -m 12G" in line for line in lines] == [False, False, True, True, True]
    for args, port in zip(lines, (23960, 23964, 23960, 23962, 23960), strict=True):
        assert f"hostfwd=tcp:127.0.0.1:{port}-:22" in args
    for slot in range(8):
        with (slots / f"{slot}.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    control_env = {
        **base_env,
        "HALO_SWE_CONTROL_GUEST_MEMORY_GIB": "8",
        "HALO_SWE_GUEST_CPUS": "4",
        "HALO_SWE_PATCH_CPUS": "2",
    }
    command = ["bash", str(worker), "--instance", issue]
    cold = subprocess.run(
        [*command, "--batch", "jobs.jsonl"],
        env={**control_env, "HALO_SWE_REQUIRE_WARM_GUEST": "1"},
        capture_output=True,
        timeout=5,
        check=False,
    )
    assert cold.returncode == 75 and b"No warm SWE spare guest snapshot" in cold.stderr
    assert qemu_log.read_text().splitlines() == lines
    subprocess.run([*command, "--controls"], env=control_env, capture_output=True, check=True, timeout=5)
    subprocess.run([*command, "--batch", "jobs.jsonl"], env=control_env, capture_output=True, check=True, timeout=5)
    controls, batch = qemu_log.read_text().splitlines()[-2:]
    assert "-smp 4 -m 8G" in controls
    assert "-smp 4 -m 12G" in batch


def test_warm_snapshot_is_shared_by_fixtures_with_the_same_image(tmp_path, monkeypatch):
    worker = Path(__file__).with_name("software_worker.sh")
    phase = tmp_path / "private_record/phase1"
    vm = phase / "swe-vm"
    software = phase / "mixed-rl/software"
    vm.mkdir(parents=True)
    for name in ("grading-overlay.qcow2", "noble-server-cloudimg-amd64.img", "worker.lock"):
        (vm / name).touch()
    image = software / "smith-images/project/image.tar"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"image")
    fixtures = {}
    for iid in ("org__project.1234.first", "org__project.1234.second"):
        fixture = software / "smith-fixtures" / iid
        fixture.mkdir(parents=True)
        (fixture / "binding.json").write_text('{"public_image":"org/project"}')
        (fixture / "image.tar").symlink_to(image)
        fixtures[iid] = fixture / "image.tar"

    def precreate_snapshot(path):
        identity = subprocess.check_output(
            [
                "stat",
                "-Lc",
                "%n %s %i %Y %y",
                vm / "grading-overlay.qcow2",
                vm / "noble-server-cloudimg-amd64.img",
                path,
            ]
        )
        snapshot = software / "worker-images" / hashlib.sha256(identity).hexdigest() / "guest.qcow2"
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes(b"warm")

    monkeypatch.setenv("HALO_SWE_CHECKOUT", str(tmp_path))
    monkeypatch.setenv("HALO_SWE_SLOT_DIR", str(tmp_path / "worker-slots"))
    monkeypatch.delenv("HALO_SWE_LAUNCH_COPY", raising=False)
    first = next(iter(fixtures))
    precreate_snapshot(fixtures[first])
    subprocess.run(["bash", worker, "--instance", first, "--warm"], check=True, timeout=5)
    precreate_snapshot(image)
    for iid in fixtures:
        subprocess.run(["bash", worker, "--instance", iid, "--warm"], check=True, timeout=5)
