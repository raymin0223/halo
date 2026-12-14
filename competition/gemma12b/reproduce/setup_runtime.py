"""Prepare public dependencies in advance, or check a local Inkling v6 runtime offline."""

# ruff: noqa: T201
import argparse
import ctypes
import fcntl
import hashlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
RECIPE = HERE.parent
ROOT = RECIPE.parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))

from competition.gemma12b.agents import app, research, support  # noqa: E402
from competition.gemma12b.mixed_rl import support_assets  # noqa: E402

STORE = ROOT / "private_record"
MODELS = STORE / "models"
INITIAL = MODELS / "looped-gemma-4-E4B-it-arch-v6"
MIXED = STORE / "phase1/mixed-rl"
TAU = support.UPSTREAM.parent / "tau2-venv"
RESEARCH = support.UPSTREAM.parent / "research"
APP = STORE / ".venv-appworld"
SERVE = STORE / ".venv-agent-serve"
TRAIN = STORE / ".venv-b200"
FIXTURES = MIXED / "app/venv"
TAU_REPO = "https://github.com/sierra-research/tau2-bench.git"
RL = support.AREAL / "tau2_rl_train.jsonl"
TRAIN_IDS = "93d9fe71e7a2e3b7529803d4a20b604f4ebf5ae806f321081140238068189d37"
# convert.py with torch 2.11.0+cu130, safetensors 0.8.0, Inkling 6.0 and seed 42.
SEED_FILES = {
    "config.json": "5d440b5d1b5e8c89bc5e507a6c8e0fb5c50024bf56137683c2d3e6435e10083c",
    "model.safetensors.index.json": "761711f01724858f9a8840590b0b96580311d055a0d6aa8cc5eb1bc957083b2a",
}
ADDITIONS = {"bytes": 647_160_632, "sha256": "12cfcb7c39765ce41f4b6eeb949ff38c1f273e3ed42edfe647d9b7a986643b0c"}
TAU_PINS = (
    "gymnasium==1.2.2",
    "setuptools==80.10.2",
    "litellm==1.112.1",
    "openai==3.62.2",
    "pydantic==2.14.4",
    "python-dotenv==1.2.4",
    "pillow==13.0.0",
    "huggingface-hub==2.5.0",
    "requests==2.34.2",
    "httpx==0.29.0",
)
RESEARCH_PINS = ("openai==2.15.0",)
APP_PINS = (HERE / "app-requirements.txt").read_text().splitlines()
SOURCES = json.loads((RECIPE / "sources.json").read_text())
E4B = json.loads((RECIPE / "looped/e4b_source.json").read_text())
TEACHER = json.loads((HERE / "teacher_source.json").read_text())


def model_sources(eval_only):
    return [E4B, SOURCES["model"]] + ([] if eval_only else [TEACHER])


def verify_file(path, spec, *, verify_weights):
    size = path.stat().st_size
    if size != spec["bytes"]:
        raise ValueError(f"Wrong byte count for {path}")
    if path.suffix == ".safetensors" and not verify_weights:
        return
    if "git_blob" in spec:
        digest = hashlib.sha1(f"blob {size}\0".encode() + path.read_bytes()).hexdigest()
        expected = spec["git_blob"]
    else:
        digest, expected = research.sha(path), spec["sha256"]
    if digest != expected:
        raise ValueError(f"Digest mismatch for {path}")


def check_initial(verify_weights):
    for name, digest in SEED_FILES.items():
        verify_hash(INITIAL / name, digest)
    for name, spec in E4B["files"].items():
        if name == "config.json":
            continue
        target = "model-00001-of-00002.safetensors" if name == "model.safetensors" else name
        verify_file(INITIAL / target, spec, verify_weights=verify_weights)
    verify_file(INITIAL / "model-00002-of-00002.safetensors", ADDITIONS, verify_weights=verify_weights)
    for name in ("modeling_looped_e4b.py", "loop_readers.py", "inkling_layout.py"):
        if (INITIAL / name).read_bytes() != (RECIPE / "looped" / name).read_bytes():
            raise ValueError(f"Seed checkpoint contains a different {name}")


def check_host():
    if sys.platform != "linux" or os.uname().machine != "x86_64":
        raise RuntimeError("These workers require x86-64 Linux")
    ctypes.CDLL("libseccomp.so.2")
    if ctypes.CDLL(None).syscall(444, 0, 0, 1) < 3:
        raise RuntimeError("Application workers require Landlock ABI 3 or later")


def check_idle():
    for path in (*MIXED.glob("*/.online.lock"), *(STORE / "reproduction").glob("*/*/.online.lock")):
        with path.open("rb") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"Online training is active in {path.parent}. Prepare a fresh clone.") from exc


def run(*args):
    return subprocess.run(args, check=True, cwd=ROOT)


def check_tau():
    head = subprocess.check_output(["git", "-C", support.UPSTREAM, "rev-parse", "HEAD"], text=True).strip()
    if head != support.REV:
        raise ValueError(f"Wrong tau2-bench revision at {support.UPSTREAM}")
    run("git", "-C", support.UPSTREAM, "diff", "--quiet", "HEAD")


def prepare_tau():
    # The older setup_support.sh ends with a separate SFT overlap audit that needs non-release files.
    if not support.UPSTREAM.exists():
        assets = support.UPSTREAM.parent
        assets.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=assets) as temp:
            checkout = Path(temp) / "tau2"
            run("git", "init", "-q", checkout)
            run("git", "-C", checkout, "fetch", "--depth=1", TAU_REPO, support.REV)
            run("git", "-C", checkout, "checkout", "-q", "--detach", "FETCH_HEAD")
            checkout.rename(support.UPSTREAM)
    check_tau()


def verify_hash(path, digest):
    if research.sha(path) != digest:
        raise ValueError(f"Digest mismatch for {path}")


def check_assets(eval_only):
    check_tau()
    data = SOURCES["agenthop"]
    if data["revision"] != research.DATA_REV:
        raise ValueError("AgentHop data and harness revisions disagree")
    for name, spec in data["files"].items():
        verify_file(research.DATA / name, spec, verify_weights=True)
    verify_hash(research.DATA / "audit/recall_labels.jsonl", research.LABEL_HASH)
    for name, digest in research.CODE_FILES.items():
        verify_hash(research.CODE / name, digest)
    verify_hash(app.STORE / "data-0.1.0.bundle", app.BUNDLE)
    verify_hash(app.STORE / "gen_tasks.jsonl", app.AWM_TASKS)
    for split, expected in {"train": TRAIN_IDS, **app.SPLIT_HASHES}.items():
        ids = app.STORE / "data/datasets" / f"{split}.txt"
        verify_hash(ids, expected)
        for line in ids.read_text().splitlines():
            task = app.STORE / "data/tasks" / line.partition(":")[0]
            if (
                not (task / "specs.json").is_file()
                or not (task / "dbs").is_dir()
                or not (task / "ground_truth").is_dir()
            ):
                raise FileNotFoundError(f"Incomplete AppWorld task at {task}")
    run(
        APP / "bin/python",
        "-c",
        "from competition.gemma12b.agents.app_react import STORE, PROMPT_SHA256; "
        "from competition.gemma12b.agents.app import checksum; "
        "raise SystemExit(0 if checksum(STORE/'react-a072b7a/instructions.txt') == PROMPT_SHA256 else 'Bad ReAct prompt')",
    )
    if not eval_only:
        verify_hash(RL, support.RL_SHA)
        for name, digest in support_assets.SNAPSHOT_DIGESTS.items():
            verify_hash(support.AREAL / "tau2_rl_database" / name, digest)


def check_env(folder, pins):
    run(
        folder / "bin/python",
        "-c",
        """
import sys
from importlib.metadata import version
if sys.version_info[:2] != (3, 12):
    raise SystemExit('Expected Python 3.12 in ' + sys.prefix)
for pin in sys.argv[1:]:
    package, expected = pin.split('==')
    actual = version(package)
    if actual != expected:
        raise SystemExit(f'{sys.prefix} needs {pin}, found {actual}')
""",
        *pins,
    )


def check_environments(eval_only):
    check_env(TAU, ("tau2==0.2.1.dev0", *TAU_PINS))
    check_env(RESEARCH, RESEARCH_PINS)
    check_env(APP, (f"appworld=={app.APPWORLD}", "jinja2==3.1.6"))
    check_env(SERVE, ("vllm==0.26.0", "torch==2.11.0+cu130", "transformers==5.12.1"))
    if not eval_only:
        check_env(TRAIN, ("torch==2.11.0+cu130", "transformers==5.24.1", "trl==1.14.2", "safetensors==0.8.0"))
        check_env(FIXTURES, APP_PINS)


def prepare(eval_only, dry_run):
    def execute(*args):
        print("+", shlex.join(map(str, args)), flush=True)
        if not dry_run:
            run(*args)

    def install(folder, *pins):
        python = folder / "bin/python"
        if dry_run or not python.exists():
            execute("uv", "--no-config", "venv", "--python", "python3.12", folder)
        execute("uv", "--no-config", "pip", "install", "--python", python, *pins)

    if not dry_run:
        check_idle()
        check_host()
    print(f"Check out {TAU_REPO} at {support.REV}", flush=True)
    if not dry_run:
        prepare_tau()
    install(TAU, "-e", support.UPSTREAM, *TAU_PINS)
    install(RESEARCH, *RESEARCH_PINS)
    execute(RESEARCH / "bin/python", RECIPE / "agents/research.py", "setup")
    execute("bash", RECIPE / "agents/setup_appworld.sh")
    execute(
        APP / "bin/python", "-c", "from competition.gemma12b.agents.app_react import prepare_prompt; prepare_prompt()"
    )
    execute("bash", RECIPE / "agents/setup_serve.sh")
    if not eval_only:
        install(FIXTURES, "-r", HERE / "app-requirements.txt")
        execute("bash", RECIPE / "setup_gpu.sh")
        url = f"{support_assets.HUB}/datasets/{support_assets.REPO}/resolve/{support_assets.REV}/{RL.name}"
        print(f"Verify {url} and nine AReaL database snapshots", flush=True)
        if not dry_run:
            research.fetch_checked(RL, url, support.RL_SHA)
            support_assets.fetch_snapshots()
    if not dry_run:
        check_environments(eval_only)
        check_assets(eval_only)
    for source in model_sources(eval_only):
        dest = MODELS / Path(source["repo"]).name
        files = [name for name in source["files"] if dry_run or not (dest / name).exists()]
        if files:
            execute(
                TAU / "bin/hf",
                "download",
                source["repo"],
                *files,
                "--revision",
                source["revision"],
                "--local-dir",
                dest,
            )
        if not dry_run:
            for name, spec in source["files"].items():
                verify_file(dest / name, spec, verify_weights=True)
    if not eval_only and (dry_run or not INITIAL.exists()):
        execute(
            TRAIN / "bin/python",
            RECIPE / "looped/convert.py",
            "--model",
            "e4b",
            "--inkling-arch-version",
            "6.0",
            "--seed",
            "42",
        )
    if not dry_run and not eval_only:
        check_initial(True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    start = actions.add_parser("prepare", help="Install workers, fetch upstream files and verify them")
    start.add_argument("--dry-run", action="store_true", help="Print the fresh-clone plan without network access")
    check = actions.add_parser("check", help="Verify local resources without installing or downloading")
    check.add_argument("--verify-weights", action="store_true", help="Read and hash the upstream weight files")
    for action in (start, check):
        action.add_argument(
            "--eval-only", action="store_true", help="Skip the teacher, training workers and seed model"
        )
    args = parser.parse_args()
    os.umask(0o077)
    os.environ.update(PYTHONDONTWRITEBYTECODE="1", PYTHON_DOTENV_DISABLED="1", HF_HUB_DISABLE_TELEMETRY="1")
    size = sum(spec["bytes"] for model in model_sources(args.eval_only) for spec in model["files"].values())
    print(f"Upstream model files in this plan total {size / 1e9:.2f} GB", flush=True)
    if args.action == "prepare":
        prepare(args.eval_only, args.dry_run)
        if args.dry_run:
            return
    else:
        check_host()
        check_environments(args.eval_only)
        check_assets(args.eval_only)
        for model in model_sources(args.eval_only):
            for name, spec in model["files"].items():
                verify_file(MODELS / Path(model["repo"]).name / name, spec, verify_weights=args.verify_weights)
        if not args.eval_only:
            check_initial(args.verify_weights)
    print("Runtime and upstream asset checks passed. Validate the restored release and candidate separately.")


if __name__ == "__main__":
    main()
