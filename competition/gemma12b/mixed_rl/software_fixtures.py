"""Prepare pinned public branches for the retained PrettyTable maintenance tasks."""

import hashlib
import json
import os
import subprocess

import pyarrow.parquet as pq

from competition.gemma12b.mixed_rl.software_reward import ROOT

ASSETS = ROOT / "private_record/phase1/mixed-rl/software"
FAMILY = ASSETS / "prettytable"


def main():
    refs = FAMILY / "branches.git"
    bundle = FAMILY / "fixture.bundle"
    FAMILY.mkdir(parents=True, exist_ok=True)
    (FAMILY / "empty.diff").write_bytes(b"")
    tasks = [json.loads(line) for line in (ASSETS / "tasks.jsonl").open()]
    selected = [t for t in tasks if t["id"].startswith("prettytable__prettytable.ca90b055.")]
    if not bundle.is_file():
        env = {**os.environ, "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1", "GIT_TERMINAL_PROMPT": "0"}
        subprocess.run(["git", "init", "--bare", "--quiet", str(refs)], check=True)
        commands = ["git", "--git-dir=" + str(refs)]
        subprocess.run(
            [
                *commands,
                "fetch",
                "--no-tags",
                "https://github.com/swesmith/prettytable__prettytable.ca90b055.git",
                *["+refs/heads/{0}:refs/heads/{0}".format(t["id"]) for t in selected],
            ],
            check=True,
            env=env,
            timeout=180,
        )
        tmp = bundle.with_suffix(".tmp")
        subprocess.run([*commands, "bundle", "create", str(tmp), "--branches"], check=True)
        tmp.replace(bundle)
    bundle_heads = dict(
        line.split()[::-1]
        for line in subprocess.check_output(["git", "bundle", "list-heads", str(bundle)], text=True).splitlines()
    )
    for task in selected:
        iid, env = task["id"], task["env"]
        source = ROOT / "private_record/sources" / env["source_file"]
        table = pq.read_table(
            source,
            columns=[
                "instance_id",
                "repo",
                "image_name",
                "problem_statement",
                "patch",
                "FAIL_TO_PASS",
                "PASS_TO_PASS",
            ],
        )
        row = table.slice(env["source_row"], 1).to_pylist()[0]
        if row["instance_id"] != iid or row["problem_statement"].strip() != task["prompt"]:
            raise ValueError("Source address no longer matches")
        git = ["git", "--git-dir=" + str(refs)]
        head, bug, parent = subprocess.check_output(
            [*git, "rev-parse", iid, iid + "^", iid + "^^"], text=True
        ).splitlines()
        if head != bundle_heads["refs/heads/" + iid]:
            raise ValueError("Private grading bundle does not contain the pinned branch")
        dest = FAMILY / iid
        dest.mkdir(exist_ok=True)
        (dest / "fixture.json").write_text(json.dumps([row], ensure_ascii=False) + "\n")
        # Independent constructive positive control on the same checkout as the policy patch.
        fix = subprocess.check_output([*git, "diff", "--binary", bug, parent, "--"])
        (dest / "positive.diff").write_bytes(fix)
        (dest / "binding.json").write_text(
            json.dumps(
                {
                    "instance_id": iid,
                    "source": "swe_smith",
                    "dataset_revision": env["dataset_revision"],
                    "base_commit": bug,
                    "agent_base_commit": head,
                    "parent_commit": parent,
                    "branch_bundle_sha256": hashlib.sha256(bundle.read_bytes()).hexdigest(),
                    "fixture_sha256": hashlib.sha256((dest / "fixture.json").read_bytes()).hexdigest(),
                    "positive_diff_sha256": hashlib.sha256(fix).hexdigest(),
                },
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
