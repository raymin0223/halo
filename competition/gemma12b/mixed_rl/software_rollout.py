"""Run OpenHands on a pinned SWE training tree and retain the sampled student action probabilities."""

# ruff: noqa: PLC0415
import argparse
import json
import subprocess
import tarfile
import time
from contextlib import ExitStack, closing, contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryFile
from threading import Lock

from competition.gemma12b.mixed_rl.pool import ROOT
from competition.gemma12b.mixed_rl.software_limits import GUEST_CPUS_ENV, PATCH_CPUS_ENV, guest_cpus, patch_cpus

WORKER = Path(__file__).with_name("software_worker.sh")
RUNTIME = ROOT / "private_record/.venv-openhands/bin/python"


@dataclass
class Guest:
    process: subprocess.Popen
    ready: Path
    users: int = 0


_guests = {}
_lock = Lock()


@contextmanager
def shared_guest(instance, directory):
    """Concurrent attempts on the same task share the guest daemon and create independent workspaces."""
    with _lock:
        if instance not in _guests:
            ready = directory / "guest-socket"
            with (directory / "guest.log").open("xb") as log:
                process = subprocess.Popen(
                    ["bash", str(WORKER), "--instance", instance, "--actor-socket", str(ready)],
                    stdin=subprocess.PIPE,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    cwd=ROOT,
                )
            _guests[instance] = Guest(process, ready)
        entry = _guests[instance]
        entry.users += 1
        process, ready = entry.process, entry.ready
    try:
        deadline = time.monotonic() + 900
        while not ready.is_file():
            if process.poll() is not None:
                raise RuntimeError(f"SWE guest startup exited {process.returncode}. See {ready.parent}/guest.log")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"SWE guest startup deadline. See {ready.parent}/guest.log")
            time.sleep(1)
        yield ready.read_text().strip()
    finally:
        with _lock:
            entry.users -= 1
            last = entry.users == 0
            if last:
                del _guests[instance]
                process.stdin.close()
        if last:
            process.wait()


class IssueGuest:
    """Hold one lazily acquired grading socket through all actor containers and final scoring."""

    def __init__(self, instance):
        self.instance = instance
        self.socket = None
        self._stack = ExitStack()
        self._lock = Lock()

    def acquire(self, directory):
        with self._lock:
            if self.socket is None:
                self.socket = self._stack.enter_context(shared_guest(self.instance, directory))
            return self.socket

    def close(self):
        with self._lock:
            self._stack.close()
            self.socket = None


def run_software(row, student, seed, episode_dir, *, guest=None):
    """Collect one independently seeded trajectory via the dedicated OpenHands runtime."""
    directory = Path(episode_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    request = directory / "actor-request.json"
    with request.open("x") as out:
        json.dump({"row": row, "student": student, "seed": seed}, out)
    if guest is not None and guest.instance != row["id"]:
        raise ValueError("Guest belongs to another SWE issue")
    lease = nullcontext(guest.acquire(directory)) if guest is not None else shared_guest(row["id"], directory)
    with lease as socket, (directory / "actor.log").open("xb") as log:
        subprocess.run(
            [str(RUNTIME), "-m", "competition.gemma12b.mixed_rl.software_rollout", str(request), socket],
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=4 * 3600 + 900,
            env={
                "PATH": "/usr/local/bin:/usr/bin:/bin",
                "HOME": str(directory),
                "LC_ALL": "C.UTF-8",
                "LITELLM_LOCAL_MODEL_COST_MAP": "True",
                "DO_NOT_TRACK": "1",
                GUEST_CPUS_ENV: str(guest_cpus()),
                PATCH_CPUS_ENV: str(patch_cpus()),
            },
        )
    return json.loads((directory / "actor-evidence.json").read_bytes())


def replay_llm(turns):
    """Capture vLLM's original response before the OpenHands/LiteLLM adapter rewrites its tool calls."""
    import httpx
    from openai import AsyncOpenAI

    from competition.gemma12b.agents.swe_openhands_sdk import LLM
    from competition.gemma12b.mixed_rl.oprd_replay import capture_student_turn

    class ReplayLLM(LLM):
        async def _atransport_call(self, **kwargs):
            expected = self.model.removeprefix("openai/")

            async def capture(response):
                if response.is_success:
                    await response.aread()
                    body = response.json()
                    if body["model"] != expected:
                        raise ValueError("Student endpoint returned a different checkpoint or depth")
                    turns.append(capture_student_turn(body, logprobs_mode="processed_logprobs", top_p=1.0, top_k=-1))

            async with AsyncOpenAI(
                api_key="local",
                base_url=self.base_url,
                max_retries=0,
                http_client=httpx.AsyncClient(trust_env=False, event_hooks={"response": [capture]}),
            ) as client:
                # Set logprobs options on the actual provider call, including its unmodified token IDs.
                kwargs["extra_body"] = {
                    **(kwargs.get("extra_body") or {}),
                    "return_token_ids": True,
                    "return_tokens_as_token_ids": True,
                }
                return await super()._atransport_call(client=client, logprobs=True, top_logprobs=0, **kwargs)

    return ReplayLLM


def software_inputs(row):
    from competition.gemma12b.mixed_rl import software_gym, software_reward

    iid = row["id"]
    if not software_reward.is_ready(row):
        raise ValueError("SWE native controls are pending for the selected issue")
    if row["source"] == "swe_gym":
        task, pin = software_gym.source(iid)
        image, commit, bundle = pin["image"], pin["base_commit"], None
        layers = pin["rootfs_diff_ids"]
    else:
        task, pin = software_reward.native_inputs(iid)
        default = software_reward.fixture()[1]
        image = pin.get("public_image", default["public_image"])
        layers = pin.get("rootfs_diff_ids", default["verified_image_diff_ids"])
        commit, bundle = pin["agent_base_commit"], software_reward.bundle_for(iid)
    if task["problem_statement"].strip() != row["prompt"] or pin["dataset_revision"] != row["env"]["dataset_revision"]:
        raise ValueError("Actor prompt or task revision differs from the pinned issue")
    return image + ":i-was-a-digest", layers, commit, bundle


def smith_snapshot(bundle, row):
    from competition.gemma12b.agents.swe_workspace import PREP

    def prepare(client, image, prep_args):
        # Only the trusted initializer can see the branch bundle. The actor receives a single-root tree.
        box = client.containers.run(image, ["/bin/sleep", "infinity"], detach=True, **prep_args)
        try:
            with TemporaryFile() as archive:
                with tarfile.open(fileobj=archive, mode="w") as tar:
                    tar.add(bundle, arcname="issue.bundle", recursive=False)
                archive.seek(0)
                if not box.put_archive("/tmp", archive):
                    raise RuntimeError("Cannot copy pinned Smith branch to initializer")
            fetch = 'git -c safe.directory=/testbed -C /testbed fetch -q /tmp/issue.bundle "refs/heads/$2"\n'
            result = box.exec_run(
                ["/bin/bash", "-euo", "pipefail", "-c", fetch + PREP, "prepare", row["base_commit"], row["id"]]
            )
            if result.exit_code:
                raise RuntimeError(f"Cannot export pinned Smith tree: {result.output[-2000:]!r}")
        finally:
            box.remove(force=True, v=True)

    return prepare


def collect(request, socket):
    import docker
    from competition.gemma12b.agents.swe_openhands_sdk import run_issue
    from competition.gemma12b.agents.swe_workspace import pinned_workspace

    data = json.loads(request.read_bytes())
    row = data["row"]
    tag, layers, commit, bundle = software_inputs(row)
    if not socket.startswith("/tmp/halo-swe-") or Path(socket).name != "docker.sock" or not Path(socket).is_socket():
        raise ValueError("Expected a private SWE guest socket")
    alias, endpoint = data["student"]
    actor_row = {"id": row["id"], "base_commit": commit, "problem_statement": row["prompt"]}
    turns = []
    with closing(docker.DockerClient(base_url="unix://" + socket, timeout=900)) as client:
        image = client.images.get(tag)
        if image.attrs["RootFS"]["Layers"] != layers:
            raise ValueError("Guest image differs from the pinned training environment")
        prepare = smith_snapshot(bundle, actor_row) if bundle else None
        with pinned_workspace(actor_row, client, image.id, prepare=prepare) as box:
            result = run_issue(
                actor_row,
                box,
                endpoint,
                alias,
                data["seed"],
                request.parent,
                training_llm=replay_llm(turns),
                context_tokens=None,
            )
            if result["status"] != "completed" or not turns:
                raise RuntimeError(f"SWE student trajectory incomplete: {result['stop_reason']}; see {request.parent}")
            evidence = {
                "patch": box.patch(),
                "student_turns": turns,
                "assistant_output_tokens": [len(t["token_ids"]) for t in turns],
            }
    tmp = request.parent / "actor-evidence.tmp"
    tmp.write_text(json.dumps(evidence, separators=(",", ":")))
    tmp.replace(request.parent / "actor-evidence.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("socket")
    args = parser.parse_args()
    collect(args.request, args.socket)
