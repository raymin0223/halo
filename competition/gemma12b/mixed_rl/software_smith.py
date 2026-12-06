"""Prepare a retained SWE-smith task's official image, issue branch, and native controls on demand."""

import argparse
import fcntl
import json
import os
import re
import subprocess
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import pyarrow.parquet as pq
import requests

from competition.gemma12b.mixed_rl import software_fixtures, software_offline_data
from competition.gemma12b.mixed_rl.pool import atomic
from competition.gemma12b.mixed_rl.software_gym import CRANE, POOL
from competition.gemma12b.mixed_rl.software_reward import ROOT, digest


def cmd(args, **options):
    return subprocess.check_output(args, **options).decode().strip()


def public_profile(origin):
    """Share the public repository metadata across all of its issues."""
    owner, repo = origin.split("/")
    cache = POOL / "smith-profiles"
    path = cache / owner / f"{repo}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.is_file():
            payload = path.read_bytes()
        else:
            with (cache / ".fetch.lock").open("a") as network_lock:
                fcntl.flock(network_lock, fcntl.LOCK_EX)
                retry_at = cache / "retry-at"
                for _ in range(3):
                    if retry_at.is_file():
                        time.sleep(max(0, float(retry_at.read_text()) - time.time()))
                    lookup = requests.get("https://api.github.com/repos/" + origin, timeout=30)
                    limited = lookup.status_code == 429 or (
                        lookup.status_code == 403
                        and (
                            lookup.headers.get("X-RateLimit-Remaining") == "0"
                            or "Retry-After" in lookup.headers
                            or "rate limit" in lookup.text.lower()
                        )
                    )
                    if not limited:
                        break
                    reset = lookup.headers.get("X-RateLimit-Reset", "")
                    delay = lookup.headers.get("Retry-After", "")
                    until = time.time() + (int(delay) if delay.isdecimal() else 60)
                    if lookup.headers.get("X-RateLimit-Remaining") == "0" and reset.isdecimal():
                        until = max(until, int(reset) + 1)
                    atomic(retry_at, str(until).encode())
                lookup.raise_for_status()
                payload = lookup.content
            if json.loads(payload).get("private") is not False:
                raise ValueError("Only public source projects can be staged")
            atomic(path, payload)
    if json.loads(payload).get("private") is not False:
        raise ValueError("Only public source projects can be staged")
    return payload


def prepare_runtime(directory, binding):
    software_offline_data.prepare(directory, binding)
    if binding["upstream_repo"].lower() == "life4/textdistance" and binding["public_image"].endswith(".c3aca916"):
        # Use Hypothesis's upstream CI profile for reproducible compression examples.
        binding["hypothesis_profile"] = "ci"


def prepare(iid):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", iid):
        raise ValueError("Invalid Smith task ID")
    task = next(
        (
            t
            for line in (POOL / "tasks.jsonl").open()
            if (t := json.loads(line))["id"] == iid and t["source"] == "swe_smith"
        ),
        None,
    )
    if not task:
        raise ValueError("Issue is outside the admitted maintenance set")
    if iid.startswith("prettytable__prettytable.ca90b055."):
        if not (software_fixtures.FAMILY / iid / "binding.json").is_file():
            software_fixtures.main()
        return
    env = task["env"]
    dest = POOL / "smith-fixtures" / iid
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "prepare.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        binding_file = dest / "binding.json"
        if binding_file.exists():
            pin = json.loads(binding_file.read_bytes())
            previous = pin.copy()
            prepare_runtime(dest, pin)
            if pin != previous:
                tmp = dest / "binding.tmp"
                tmp.write_text(json.dumps(pin, indent=2) + "\n")
                tmp.replace(binding_file)
            return
        source = ROOT / "private_record/sources" / env["source_file"]
        row = pq.read_table(source).slice(env["source_row"], 1).to_pylist()[0]
        if row["instance_id"] != iid or row["problem_statement"].strip() != task["prompt"]:
            raise ValueError("Smith source row no longer matches")
        match = re.fullmatch(r"swesmith/([A-Za-z0-9_.-]+)__([A-Za-z0-9_.-]+)[.]([0-9a-f]{8})", row["repo"])
        if not match:
            raise ValueError("Unsupported Smith repository address")
        origin = match[1] + "/" + match[2]
        profile = public_profile(origin)
        (dest / "profile.json").write_bytes(profile)
        repo = dest / "branches.git"
        git = ["git", "--git-dir=" + str(repo)]
        git_env = {
            **os.environ,
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_TERMINAL_PROMPT": "0",
        }
        cmd(["git", "init", "--bare", "--quiet", str(repo)])
        cmd(
            [
                *git,
                "fetch",
                "--no-tags",
                "https://github.com/" + row["repo"] + ".git",
                "+refs/heads/" + iid + ":refs/heads/" + iid,
            ],
            env=git_env,
            timeout=180,
        )
        head, bug, parent = cmd([*git, "rev-parse", iid, iid + "^", iid + "^^"]).splitlines()
        bundle = dest / "fixture.bundle"
        cmd([*git, "bundle", "create", str(bundle), "refs/heads/" + iid])
        fix = subprocess.check_output([*git, "diff", "--binary", bug, parent, "--"])
        (dest / "positive.diff").write_bytes(fix)
        (dest / "empty.diff").write_text("")
        raw = (json.dumps([row], ensure_ascii=False) + "\n").encode()
        (dest / "fixture.json").write_bytes(raw)
        image = row["image_name"]
        if not re.fullmatch(r"[a-z0-9_.-]+/[a-z0-9_.-]+", image):
            raise ValueError("Invalid public Smith image name")
        image_dir = POOL / "smith-images" / image.split("/")[1]
        image_dir.mkdir(parents=True, exist_ok=True)
        with (image_dir / "pull.lock").open("w") as image_lock:
            fcntl.flock(image_lock, fcntl.LOCK_EX)
            meta = image_dir / "image.json"
            if not meta.is_file():
                manifest = cmd([str(CRANE), "digest", image + ":latest"], timeout=60)
                if not re.fullmatch(r"sha256:[0-9a-f]{64}", manifest):
                    raise ValueError("Expected immutable source image digest")
                pinned = image + "@" + manifest
                config = json.loads(cmd([str(CRANE), "config", pinned], timeout=60))
                with NamedTemporaryFile(dir=image_dir, delete=False) as temp:
                    tar = Path(temp.name)
                try:
                    cmd([str(CRANE), "pull", pinned, str(tar)], timeout=1800)
                    tar.replace(image_dir / "image.tar")
                finally:
                    tar.unlink(missing_ok=True)
                meta.write_text(
                    json.dumps(
                        {"public_image": image, "image_id": manifest, "rootfs_diff_ids": config["rootfs"]["diff_ids"]}
                    )
                )
        pin = {
            **json.loads(meta.read_text()),
            "source": "swe_smith",
            "instance_id": iid,
            "dataset_revision": env["dataset_revision"],
            "base_commit": bug,
            "agent_base_commit": head,
            "parent_commit": parent,
            "upstream_repo": origin,
            "profile_sha256": digest(profile),
            "fixture_sha256": digest(raw),
            "positive_diff_sha256": digest(fix),
            "branch_bundle_sha256": digest(bundle.read_bytes()),
        }
        # The instance's stock image is reusable across this repo/commit family.
        (dest / "image.tar").unlink(missing_ok=True)
        (dest / "image.tar").symlink_to(image_dir / "image.tar")
        prepare_runtime(dest, pin)
        tmp = dest / "binding.tmp"
        tmp.write_text(json.dumps(pin, indent=2) + "\n")
        tmp.replace(binding_file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", required=True)
    prepare(parser.parse_args().instance)
