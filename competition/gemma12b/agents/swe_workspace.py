"""Offline, single-issue SWE-bench workspaces for the fixed maintenance panel."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from contextlib import contextmanager, suppress
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RECORD = ROOT / "private_record/phase1"
VM = RECORD / "swe-vm"
IMAGE_LIST = RECORD / "runs/base-5shot-b200-extended.agents/swe/official-image-digests.txt"
IMAGE_SHA = "47285b8dd366ec82d741b17fcf20b935c8a143a86550ac496b6a053764344b83"
ENV = {
    "HOME": "/tmp/halo-home",
    "PATH": "/opt/miniconda3/envs/testbed/bin:/opt/miniconda3/bin:/usr/local/bin:/usr/bin:/bin",
    "CONDA_PREFIX": "/opt/miniconda3/envs/testbed",
    "CONDA_DEFAULT_ENV": "testbed",
    "GIT_CONFIG_GLOBAL": "/dev/null",
    "GIT_CONFIG_NOSYSTEM": "1",
    "PIP_NO_INDEX": "1",
}
# Export only tree/blob objects below the original base tree, then create a new root commit.
# Image setup may have built native Python extensions that are necessary for repository tests.
PREP = r"""
base=$1
original=(git -c safe.directory=/testbed -C /testbed)
tree=$("${original[@]}" rev-parse --verify "$base^{tree}")
git init -q /snapshot
printf '%s\n' "$tree" | "${original[@]}" pack-objects --stdout --revs --window=0 | git -C /snapshot index-pack --stdin >/dev/null
git -C /snapshot symbolic-ref HEAD refs/heads/work
git -C /snapshot config user.name "SWE Workspace"
git -C /snapshot config user.email "workspace@localhost"
export GIT_AUTHOR_DATE=$( "${original[@]}" show -s --format=%aI "$base")
export GIT_COMMITTER_DATE=$( "${original[@]}" show -s --format=%cI "$base")
root=$(printf '%s\n' 'Initial workspace' | git -C /snapshot commit-tree "$tree")
git -C /snapshot update-ref refs/heads/work "$root"
git -C /snapshot reset -q --hard HEAD
test "$(git -C /snapshot rev-parse HEAD^{tree})" = "$tree"
test "$(git -C /snapshot rev-list --all --count)" = 1
! git -C /snapshot cat-file -e "$base^{commit}" 2>/dev/null
# Extensions were built by the pinned official instance image, from the exact base checkout.
# No generated source, test patch, fixture setup script or original Git database is copied.
cd /testbed
while IFS= read -r -d '' rel; do
  case "$rel" in *.so|*.so.[0-9]*) ;; *) exit 1;; esac
  test -f "$rel" && test ! -L "$rel" || continue
  test -d "/snapshot/$(dirname "$rel")" || continue
  cp --no-clobber -- "$rel" "/snapshot/$rel"
done < <("${original[@]}" ls-files --others --ignored --exclude-standard -z -- '*.so' '*.so.[0-9]*')
chown -R 1000:1000 /snapshot
"""
# A separate index and object store stay inaccessible to the agent. Diff the working tree
# against this original snapshot even if the agent stages or commits its own changes.
INIT = r"""
mkdir -m 0700 /run/halo-original
cp -R --no-preserve=ownership /testbed/.git /run/halo-original/git
git --git-dir=/run/halo-original/git --work-tree=/testbed config core.hooksPath /dev/null
"""
TRUSTED_GIT = "/run/halo-original/git"
GIT = ["git", "-c", "safe.directory=/testbed", f"--git-dir={TRUSTED_GIT}", "--work-tree=/testbed"]
DIFF = ["diff", "--cached", "--binary", "--full-index", "--no-ext-diff", "--no-textconv", "--no-renames"]
# A disposable Git directory applies the highest-priority attributes without changing
# the snapshot or worktree. Both renders read the same index, objects and original commit.
BINARY_DIFF = r"""
original=$1
shift
scratch=$(mktemp -d "$(dirname "$original")/binary.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
git init --bare -q "$scratch"
printf '%s\n' '* -diff' > "$scratch/info/attributes"
export GIT_INDEX_FILE="$original/index" GIT_OBJECT_DIRECTORY="$original/objects"
base=$(git --git-dir="$original" rev-parse HEAD)
git -c safe.directory="$PWD" --git-dir="$scratch" --work-tree="$PWD" "$@" "$base" --
"""


def _ssh():
    return [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=4",
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        f"UserKnownHostsFile={VM / 'guest-knownhosts'}",
        "-i",
        str(VM / "vm-access-ed25519"),
        "-p",
        "23952",
    ]


def _alive(pid):
    try:
        data = Path(f"/proc/{pid}/cmdline").read_bytes()
    except FileNotFoundError:
        return False
    return b"qemu-system-x86_64" in data and b"swe-bench-local" in data


@contextmanager
def docker_client():
    """Use the configured Docker engine, or exclusively boot the sealed NHN guest.

    During the guest context, subprocesses inherit its forwarded local Docker socket.
    All benchmark containers use independent network-disabled namespaces on either engine.
    """
    import docker  # noqa: PLC0415 - optional domain runtime

    if os.environ.get("DOCKER_HOST") or Path("/var/run/docker.sock").is_socket():
        client = docker.from_env(timeout=900)
        try:
            client.ping()
            yield client
        finally:
            client.close()
        return

    with (VM / "worker.lock").open("a") as lock, tempfile.TemporaryDirectory(prefix="halo-swe-ws-") as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX)
        pidfile = VM / "qemu.pid"
        if pidfile.exists() and _alive(int(pidfile.read_text())):
            raise RuntimeError("A different process owns the active SWE guest")
        launch_env = dict(os.environ)
        launch_env.setdefault("HALO_SWE_GUEST_CPUS", "16")
        launch_env.setdefault("HALO_SWE_GUEST_MEMORY", "64G")
        subprocess.run(["bash", str(VM / "start-guest.sh"), "grade"], check=True, timeout=60, env=launch_env)
        pid = int(pidfile.read_text())
        tunnel = client = None
        target = "evaluator@127.0.0.1"
        ssh = _ssh()
        try:
            parameters = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\x00")
            if b"user,id=nat,restrict=on,hostfwd=tcp:127.0.0.1:23952-:22" not in parameters:
                raise RuntimeError("SWE guest was not sealed")
            deadline = time.monotonic() + 240
            while time.monotonic() < deadline:
                try:
                    ready = subprocess.run(
                        [*ssh, target, "docker info >/dev/null"],
                        capture_output=True,
                        timeout=10,
                    )
                    if ready.returncode == 0:
                        break
                except subprocess.TimeoutExpired:
                    pass
                if not _alive(pid):
                    raise RuntimeError("SWE guest exited during boot")
                time.sleep(2)
            else:
                raise RuntimeError("SWE guest Docker daemon did not become ready")
            sock = Path(tmp) / "docker.sock"
            tunnel = subprocess.Popen(
                [
                    *ssh,
                    "-NT",
                    "-o",
                    "ExitOnForwardFailure=yes",
                    "-L",
                    f"{sock}:/var/run/docker.sock",
                    target,
                ]
            )
            for _ in range(100):
                if tunnel.poll() is not None:
                    raise RuntimeError("SWE guest Docker tunnel exited")
                if sock.is_socket():
                    break
                time.sleep(0.1)
            host = f"unix://{sock}"
            client = docker.DockerClient(base_url=host, timeout=900)
            client.ping()
            os.environ["DOCKER_HOST"] = host
            yield client
        finally:
            os.environ.pop("DOCKER_HOST", None)
            if client:
                client.close()
            if tunnel:
                tunnel.terminate()
                tunnel.wait(timeout=15)
            if _alive(pid):
                with suppress(subprocess.TimeoutExpired):
                    subprocess.run(
                        [*ssh, target, "sudo -n sync && sudo -n systemctl poweroff --no-block"],
                        capture_output=True,
                        timeout=30,
                    )
                for _ in range(60):
                    if not _alive(pid):
                        break
                    time.sleep(1)
                if _alive(pid):
                    raise RuntimeError(f"Owned SWE guest {pid} is still shutting down")


def _image(row, client):
    panel = json.loads((RECORD / "agent-panels/compare.json").read_text())["swe"]
    match = next((r for r in panel if r["id"] == row["id"]), None)
    if not match or any(match[k] != row[k] for k in ("repo", "base_commit")):
        raise ValueError("Workspace is restricted to the fixed 48 pre-fix maintenance fixtures")
    if not re.fullmatch(r"[0-9a-f]{40}", row["base_commit"]):
        raise ValueError("Invalid base revision")
    manifest = Path(os.environ.get("HALO_SWE_IMAGE_MANIFEST", IMAGE_LIST)).read_bytes()
    if hashlib.sha256(manifest).hexdigest() != IMAGE_SHA:
        raise ValueError("Unexpected official fixture manifest checksum")
    tag = "swebench/sweb.eval.x86_64." + row["id"].replace("__", "_1776_").lower() + ":latest"
    for line in manifest.decode().splitlines():
        tags, digests, image_id = line.split()
        if tag in json.loads(tags):
            (digest,) = json.loads(digests)
            image = client.images.get(digest)
            if image.id != image_id or digest not in image.attrs.get("RepoDigests", []):
                raise RuntimeError(f"Unexpected image identity for {row['id']}")
            return image_id
    raise ValueError(f"Unpinned fixture for {row['id']}")


class Workspace:
    def __init__(self, client, container, image_id):
        self.client = client
        self.container = container
        self.image_id = image_id
        self._staged = False

    def _exec(self, argv, user, limit, truncate=False):
        api = self.client.api
        eid = api.exec_create(self.container.id, argv, user=user, workdir="/testbed", environment=ENV)["Id"]
        chunks = bytearray()
        clipped = False
        for chunk in api.exec_start(eid, stream=True):
            remaining = limit - len(chunks)
            if len(chunk) > remaining:
                clipped = True
            chunks.extend(chunk[:remaining])
        rc = api.exec_inspect(eid)["ExitCode"]
        if rc is None:
            raise RuntimeError("Container command completed without exit status")
        if clipped:
            if not truncate:
                raise RuntimeError("Workspace diff exceeds the extraction limit")
            chunks.extend(b"\n[workspace output truncated]\n")
        return rc, bytes(chunks)

    def execute(self, command: str, timeout: int = 120) -> tuple[int, str]:
        """Run one non-root command in /testbed. GNU timeout returns 124 on timeout."""
        if not isinstance(command, str) or not 1 <= timeout <= 1800:
            raise ValueError("Expected a shell command with a timeout of 1 to 1800 seconds")
        self._staged = False
        rc, output = self._exec(
            [
                "/usr/bin/timeout",
                "--kill-after=3",
                str(int(timeout)),
                "/bin/bash",
                "--noprofile",
                "--norc",
                "-c",
                command,
            ],
            "1000:1000",
            131072,
            truncate=True,
        )
        return rc, output.decode(errors="replace")

    def _git(self, args):
        rc, output = self._exec([*GIT, *args], "0:0", 16 * 1024 * 1024)
        if rc:
            raise RuntimeError(f"Could not extract native worktree changes: {output[:2000]!r}")
        return output

    def _stage(self):
        if not self._staged:
            self._git(["add", "-A", "--", "."])
            self._staged = True

    def patch(self) -> str:
        self._stage()
        raw = self._git([*DIFF, "HEAD", "--"])
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            pass

        # Git's binary heuristic can classify compressed inventories and legacy text as
        # text. JSON requires UTF-8, so request Git's reversible binary representation
        # for those file sections while preserving every already-UTF-8 section verbatim.
        rc, binary = self._exec(
            ["/bin/bash", "-eu", "-c", BINARY_DIFF, "binary-diff", TRUSTED_GIT, *DIFF], "0:0", 16 * 1024 * 1024
        )
        if rc:
            raise RuntimeError(f"Could not generate a native binary patch: {binary[:2000]!r}")
        result = []
        boundary = rb"(?m)(?=^diff --git )"
        for plain, forced in zip(re.split(boundary, raw), re.split(boundary, binary), strict=True):
            if plain.partition(b"\n")[0] != forced.partition(b"\n")[0]:
                raise RuntimeError("Git binary and ordinary patch paths differ")
            try:
                result.append(plain.decode("utf-8"))
            except UnicodeDecodeError:
                if b"\nGIT binary patch\n" not in forced:
                    raise RuntimeError("Git did not produce a binary patch for non-UTF-8 content") from None
                result.append(forced.decode("utf-8"))
        return "".join(result)

    def changed_files(self) -> list[str]:
        self._stage()
        raw = self._git(["diff", "--cached", "--name-only", "-z", "--no-renames", "HEAD", "--"])
        return [os.fsdecode(name) for name in raw.split(b"\x00") if name]


def workspace(row, client):
    """Yield an offline, non-root worktree for one pinned ordinary maintenance issue."""
    return pinned_workspace(row, client, _image(row, client))


@contextmanager
def pinned_workspace(row, client, image, *, prepare=None):
    """Build one clean tree on a new volume, then expose it to the non-root actor."""
    from docker.types import Mount  # noqa: PLC0415 - optional domain runtime

    volume = client.volumes.create(labels={"halo.workspace": row["id"]})
    container = None
    try:

        def mount_at(path):
            return Mount(target=path, source=volume.name, type="volume", no_copy=True)

        prep_args = {
            "user": "0:0",
            "network_mode": "none",
            "mounts": [mount_at("/snapshot")],
            "environment": {"GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1"},
        }
        if prepare is None:
            client.containers.run(
                image,
                ["/bin/bash", "-euo", "pipefail", "-c", PREP, "prepare", row["base_commit"]],
                remove=True,
                **prep_args,
            )
        else:
            prepare(client, image, prep_args)
        container = client.containers.run(
            image,
            ["/bin/sleep", "infinity"],
            detach=True,
            user="0:0",
            mounts=[mount_at("/testbed")],
            network_mode="none",
            cap_drop=["ALL"],
            cap_add=["DAC_OVERRIDE"],
            security_opt=["no-new-privileges"],
            read_only=True,
            # Root runs only the fixed snapshot/diff operations; the agent always executes as 1000:1000.
            # /run is root-only at its top, so the workload cannot replace the trusted Git store.
            tmpfs={
                "/tmp": "rw,nosuid,nodev,mode=1777,size=1g",
                "/run": "rw,nosuid,nodev,noexec,mode=0755,size=512m",
                "/root": "rw,nosuid,nodev,noexec,mode=0700,size=1m",
                "/home": "rw,nosuid,nodev,mode=0755,size=1m",
                "/opt/miniconda3/pkgs": "rw,nosuid,nodev,noexec,size=1m",
                "/var/cache": "rw,nosuid,nodev,noexec,size=16m",
                "/var/log": "rw,nosuid,nodev,noexec,size=1m",
            },
            pids_limit=256,
            mem_limit="3g",
            nano_cpus=2_000_000_000,
            environment=ENV,
            working_dir="/testbed",
        )
        box = Workspace(client, container, image)
        rc, output = box._exec(["/bin/bash", "-eu", "-c", INIT], "0:0", 4096)
        if rc:
            raise RuntimeError(f"Could not protect the original workspace index: {output!r}")
        rc, output = box.execute("mkdir -m 700 -p /tmp/halo-home")
        if rc:
            raise RuntimeError(f"Could not create the workspace home: {output}")
        yield box
    finally:
        try:
            if container is not None:
                container.remove(force=True, v=True)
        finally:
            volume.remove()
