"""Prepare genuine, compatible OpenHands prefixes from NVIDIA's released solved trajectories.

Run from the repository root in the B200 Python environment. No source shell commands run.
The checked-in wire contract was captured from the pinned SDK evaluation entrypoint on a
scripted local three-action fixture. Only verified source observations can extend a prefix.
"""

import argparse
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile

import pyarrow.parquet as pq
import requests

# CLI reports progress while validating multi-gigabyte parquet sources.
# ruff: noqa: T201
from competition.gemma12b import sft_native_swe_edits
from competition.gemma12b import sft_software_support_6400 as prev
from competition.gemma12b import sft_software_support_rows as old

ROOT = Path(__file__).resolve().parents[2]
RECORD = ROOT / "private_record"
PHASE = RECORD / "phase1"
SRC = RECORD / "sources/native-open-swe"
OUT = PHASE / "sft-native-parts"
REPO = "nvidia/Open-SWE-Traces"
REV = "4fa4c2ae9afc6b397bc50391d43450c79993c138"
SUB = "data/openhands/deepseek_v4_flash_0731/swe-rebench-v2"
MINI_SUB = "data/minisweagent/qwen38_27b/swe-rebench-v2"
MINI_SHAS = [
    "9a3138b4decee2d957a0137dd947649be9b4ffb51aab9aac30dfc53b123beacc",
    "f64fbd9364ed06e62f40afeace8fb0250304ae6c12f70b9774a0881f4130770c",
    "eaf2eb90c5d079b0e837662f0787d4c2eb1dba6ef19581ba4e5004dac0cbcfed",
    "cd08f37c5e582c90cb28b5bb3c4b4818cfaaee7b5ac90b41b476c8cea10dffd1",
    "8cc8fe7e8e554c780e5c2f6d909e4d18618ac291e6e85ac7a91b97f3b47bb471",
    "1cd6249ce77fa056d10552e9ee1182ef717ada8d3bede9378a28d9e4efcce5f9",
    "8526df282adf593ca0ce2ff295faeb64707af48598151eaff05889a4dc077307",
    "530d08a6bd556b827e35c2a50a0056be99b7abf7a785e50dd9e8de31234bf5c8",
    "eb35a73b85dfeb764443a77b3ce565d40f9e2b02a5f808db83fd42e5fd0d35ce",
    "58b3042009bafc73975ca223155a1aec218e097996825dfe271cf89ed53b5acf",
    "dd6082c4bb3b00d5d49878fd55749935ff2300a76af16b711b4fe7e18f97d056",
    "b53759bfe0a603b7a510c25f1e86d31c7434b43253fc97bbe5a473411f2ce528",
]
SHAS = [
    "7b24511e03e25ce32ddc7fd793d159aaeb58784f26af949f004f4a2413049ee4",
    "d99eb5e81915a750e41dbbe46af7e2a0702e65dc0f00e8b8cd3e8ca72ab86bb0",
    "ecbdb8eed6cba498d489418053832298eb3638fdcd96d82c83b44aa68bebecc2",
    "ca781bdf809d5a4c89657134835e6bbd1e2486520a4909784604109dc4f9f96a",
    "30406ce544269abd3ba3a545ef3e641d79ccfd75674bc40050c9ec3292435d2e",
    "7b8a34c37d8e91b203ca27f218a5256fba6e6d69be03b8c3a79c9dd8f08fa67d",
    "44d991fcf648a074fc1236bd32690f086d25cee522b7c891951005e880bf3e34",
    "1240545d04b58f5b104533ccf43997ff60352cf3e59b56d3e47de522b05d9b40",
    "484addbd5c10a16cf1809be9f3f8827e6d13a2c9dc51e10a0733ac7bc1ee8c67",
    "8ac279a424eb1c8dae89feea48048d88481f03e6f3484a41aba7a5f5d3545c46",
]
WIRE_PATH = Path(__file__).with_name("sft_native_swe_wire.json")
WIRE_SHA = "b38f8997bf5b97a22449e03c076d78b74e8bc555ebb7f99cc3236de402e7a12b"
WIRE = json.loads(WIRE_PATH.read_bytes())
LICENSES = {"MIT", "BSD-2-Clause", "BSD-3-Clause", "Apache-2.0"}
# Closed selection of ordinary scientific, formatting, CLI, tabular and test maintenance projects.
PROJECTS = set(
    """
PennyLaneAI/pennylane pandas-dev/pandas Qiskit/qiskit-terra Qiskit/qiskit pallets/click
pyccel/pyccel pybamm-team/PyBaMM python-attrs/attrs narwhals-dev/narwhals
Python-Markdown/markdown keras-team/keras brazilian-utils/brutils-python alteryx/woodwork
Textualize/rich alteryx/evalml theacodes/nox Materials-Consortia/optimade-python-tools
modin-project/modin wtforms/wtforms mpmath/mpmath PyCQA/pyflakes more-itertools/more-itertools
rigetticomputing/pyquil timothycrosley/isort ericmjl/pyjanitor ipython/traitlets
peopledoc/workalendar ecmwf/earthkit-data pyjanitor-devs/pyjanitor PyThaiNLP/pythainlp
cuthbertLab/music21 jax-ml/jax stfc/PSyclone litestar-org/polyfactory
MartinThoma/flake8-simplify yukinarit/pyserde yt-project/unyt python-babel/babel
MarketSquare/robotframework-robocop joke2k/faker jazzband/tablib pypa/build
google/jax pytest-dev/pyfakefs gammapy/gammapy pvlib/pvlib-python bluesky/bluesky
fatiando/harmonica PyCQA/docformatter mie-lab/trackintel astropenguin/xarray-dataclasses
omni-us/jsonargparse cubed-dev/cubed pytest-dev/pluggy vacanza/holidays tox-dev/sphinx-autodoc-typehints
tox-dev/pipdeptree pytest-dev/pytest tox-dev/tox pypa/setuptools pypa/pipx
audreyr/cookiecutter pallets/jinja samuelcolvin/pydantic s-knibbs/dataclasses-jsonschema
matplotlib/matplotlib scipy/scipy numpy/numpy sympy/sympy astropy/astropy
sphinx-doc/sphinx scikit-learn/scikit-learn scikit-image/scikit-image pydata/xarray
python-pillow/Pillow jupyter/notebook jupyter/nbconvert napari/napari
benchopt/benchopt dask/dask dask/distributed python/mypy PyCQA/isort
PyCQA/flake8 pydata/sparse
""".split()
)
EXTRA_SCOPE = re.compile(
    r"\b(?:security|exploit|vulnerab\w*|credential\w*|password|encrypt\w*|decrypt\w*|"
    r"cryptograph\w*|cyber\w*|malware|rce|sanitiz\w*|penetration|payload injection|"
    r"untrusted|unsafe (?:path|input|code)|nuclear|weapon\w*|pathogen\w*|sars[- ]cov|"
    r"virus|antiviral|toxin|plasmid|virulence|genome assembl\w*)\b",
    re.I,
)
SHELL_UNSUPPORTED = re.compile(
    r"(?:\b(?:curl|wget|sudo|chmod|chown|ssh|sshpass|docker|conda|apt-get|kill|nohup|"
    r"tmux|vim|nano|pushd|popd|source|export|alias|conda|umask|stty)\b|"
    r"\bgit\s+(?:log|blame|checkout|reset|rebase|commit|fetch|pull|remote|clone|branch|show|reflog|stash|clean)\b|"
    r"\b(?:pip\d*|uv)\s+install\b|\bsleep\s+\d+|\bpython\s+-m\s+pip\b|"
    r"(?:^|[;&]\s*)set\s+-|\$\{?(?:HOME|OLDPWD|VIRTUAL_ENV|CONDA_PREFIX|USER)\b|"
    r"(?:/root/|/proc/|/etc/|\.git/|/dev/tcp/)|https?://|(?:&&|;)\s*cd\s+\.\.)",
    re.I,
)
STDOUT = re.compile(
    r"(?:\n|^)\[The command completed with exit code (?P<rc>-?\d+)\.\]\n"
    r"\[Current working directory: (?P<cwd>[^\]\n]+)\]\n"
    r"\[Python interpreter: [^\]\n]+\]\n\[Command finished with exit code (?P=rc)\]\s*\Z"
)
MORE = re.compile(r"<response clipped>|\[\.\.\.\s*truncated|\[output (?:truncated|clipped)|<output clipped>", re.I)
PROMPT = re.compile(
    r"<uploaded_files>\s*(/workspace/[a-zA-Z0-9_.-]+)\s*</uploaded_files>.*?<issue_description>(.*?)</issue_description>",
    re.S,
)
UNAVAILABLE = re.compile(r"\b(?:str_replace_editor|execute_ipython|browsergym|task_tracker|execute_bash)\b")
SED = re.compile(r"sed\s+-n\s+['\"]?(\d+),(\d+)p['\"]?\s+(?:--\s+)?([^\s;&|]+)")
SIMPLE_PATH = re.compile(r"[\w./+-]+")
READ_HEADER = "Here's the result of running `cat -n` on "
REPAIR = re.compile(
    r"(?:\b(?:sed|perl)\b[^\n]{0,50}\s-i|\.write_text\(|\.write_bytes\(|"
    r"\b(?:patch|apply_patch)\b|\bgit\s+apply\b|\bopen\([^\n]{0,130}['\"]w[b+]?['\"]|"
    r"(?:^|[\n;])\s*(?:cat|printf|echo)\s+[^\n]*>[^&])"
)
TEST = re.compile(
    r"(?:^|&&\s*|;\s*|\n\s*|\|\|\s*)(?:[A-Z_]+=[\w.:/-]+\s+)*"
    r"(?:python[\d.]*\s+-m\s+)?(?:pytest|unittest|tox|nosetests)\b"
)
CAP = 24_000


class Incompatible(ValueError):
    pass


def shard(index, mini):
    hashes = MINI_SHAS if mini else SHAS
    source_dir = SRC / "mini-qwen38" if mini else SRC
    sub = MINI_SUB if mini else SUB
    name = f"train-{index:05d}-of-{22 if mini else 10:05d}.parquet"
    path = source_dir / name
    if not path.exists():
        source_dir.mkdir(exist_ok=True, parents=True)
        url = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{sub}/{name}"
        with requests.get(url, stream=True, timeout=(15, 180)) as response:
            response.raise_for_status()
            with NamedTemporaryFile(dir=source_dir, delete=False) as tmp:
                for buf in response.iter_content(1024 * 1024):
                    tmp.write(buf)
        old.verify_file(Path(tmp.name), hashes[index])
        os.replace(tmp.name, path)
    old.verify_file(path, hashes[index])
    return path


def inside(path, root):
    name = path.removeprefix(root + "/").removeprefix("/testbed/")
    value = PurePosixPath(name)
    return (
        str(value)
        if SIMPLE_PATH.fullmatch(name) and not value.is_absolute() and ".." not in value.parts and value.parts
        else None
    )


def observation(raw, root):
    trailer = STDOUT.search(raw)
    if not trailer or trailer["cwd"] != root or MORE.search(raw):
        raise Incompatible("shell status, cwd or output incomplete")
    return int(trailer["rc"]), raw[: trailer.start()].replace(root, "/testbed")


def read_view(args, raw, root):
    if set(args) - {"command", "path", "view_range"} or args.get("command") != "view":
        raise Incompatible("upstream editor mutation or other operation")
    path = inside(args["path"], root)
    head = READ_HEADER + args["path"] + ":\n"
    if not path or not raw.startswith(head) or MORE.search(raw):
        raise Incompatible("editor view lacks complete numbered file evidence")
    rows = []
    for line in raw[len(head) :].splitlines():
        hit = re.fullmatch(r"\s*(\d+)\t(.*)", line)
        if not hit:
            raise Incompatible("invalid numbered file observation")
        rows.append((int(hit[1]), hit[2]))
    if not rows:
        raise Incompatible("empty numbered source view")
    lo, hi = rows[0][0], rows[-1][0]
    request = args.get("view_range") or [1, -1]
    if (
        len(request) != 2
        or lo != request[0]
        or (request[1] != -1 and hi > request[1])
        or not 0 < lo <= hi < lo + 1000
        or [n for n, _ in rows] != list(range(lo, hi + 1))
    ):
        raise Incompatible("unverified file range")
    return "read_file", {"path": path, "start_line": lo, "end_line": hi}, 0, "\n".join(t for _, t in rows) + "\n"


def shell_action(args, raw, root, mini=False):
    if set(args) - {"command", "timeout", "is_input"} or args.get("is_input") or not args.get("command"):
        raise Incompatible("interactive or unsupported shell parameters")
    timeout = args.get("timeout") or 120
    if type(timeout) is not int or not 1 <= timeout <= 120:
        raise Incompatible("timeout outside target ABI")
    cmd = args["command"].replace(root, "/testbed").strip()
    if (
        "/workspace/" in cmd
        or SHELL_UNSUPPORTED.search(cmd)
        or re.search(r"\bpatch\.txt\b|COMPLETE_TASK_AND_SUBMIT", cmd)
        or re.search(r"(?:^|\n)\s*[A-Za-z_]\w*=[^\n;]+\Z", cmd)
        or re.search(r"(?<!&)&\s*$", cmd)
    ):
        raise Incompatible("shell depends on unavailable state, network or history")
    if mini:
        observed = json.loads(raw)
        if (
            set(observed) != {"returncode", "output"}
            or type(observed["returncode"]) is not int
            or not isinstance(observed["output"], str)
            or MORE.search(observed["output"])
        ):
            raise Incompatible("source shell result lacks complete stdout and exit status")
        rc, out = observed["returncode"], observed["output"]
    else:
        rc, out = observation(raw, root)
    # Source keeps persistent CWD; accept only a repository-root shell whose recorded final CWD is the root.
    # A simple bare cd-and-finish could set state for a later command, so support only the known root.
    if re.fullmatch(r"cd\s+.+", cmd) and "&&" not in cmd and ";" not in cmd and cmd != "cd /testbed":
        raise Incompatible("persistent working directory")
    stateless = cmd.removeprefix("cd /testbed && ").strip()
    path = None
    m = SED.fullmatch(stateless)
    if rc == 0 and m and 0 < int(m[1]) <= int(m[2]) < int(m[1]) + 1000:
        path = inside(m[3], root)
        reader = {"path": path, "start_line": int(m[1]), "end_line": int(m[2])}
    elif rc == 0 and re.fullmatch(r"cat\s+[^\s;&|]+", stateless) and len(out.splitlines()) < 200:
        path = inside(stateless.split()[1], root)
        reader = {"path": path}
    if path:
        return "read_file", reader, rc, out
    new = {"command": cmd}
    if "timeout" in args:
        new["timeout"] = timeout
    return "terminal", new, rc, out


def parse_row(row, shard_idx, index, mini=False):
    if (
        row["language"].lower() != "python"
        or row["resolved"] != 1
        or row["repo"] not in PROJECTS
        or row["license"] not in LICENSES
    ):
        raise Incompatible("outside source eligibility")
    ms = row["messages"]
    turns = sum(m["role"] == "assistant" for m in ms)
    if not 1 <= turns <= 50 or row["hf_dataset_name"] != "nebius/SWE-rebench-V2":
        raise Incompatible("source turn limit or task family")
    teacher = row["metadata"]["teacher_model"]
    observed_teacher = ("Qwen3.8-27B", "xhigh") if mini else ("DeepSeek-V4-Flash-0731", "max")
    if teacher != {"name": observed_teacher[0], "enable_thinking": True, "reasoning_effort": observed_teacher[1]}:
        raise Incompatible("teacher mismatch")
    if mini:
        prompt = re.search(
            r"<pr_description>\s*Consider the following PR description:\s*(.*?)</pr_description>",
            ms[1]["content"],
            re.S,
        )
        if (
            not prompt
            or "/testbed (this is the working directory for all your subsequent commands)" not in ms[1]["content"]
            or "Every action is executed in a new subshell" not in ms[1]["content"]
        ):
            raise Incompatible("unverified stateless shell")
        root, issue = "/testbed", prompt[1].strip()
    else:
        prompt = PROMPT.search(ms[1]["content"])
        if not prompt:
            raise Incompatible("source task envelope")
        root, issue = prompt[1], prompt[2].strip()
    if EXTRA_SCOPE.search(issue) or prev.SECURITY_SCOPE.search(issue):
        raise Incompatible("outside benign maintenance scope")
    # Screen the entire source episode, including discarded suffix and both patch payloads.
    content = json.dumps(
        [issue, ms[2:], row["metadata"]["reference_patch"], row["metadata"]["model_patch"]], ensure_ascii=False
    )
    if (
        old.SECURITY.search(content)
        or prev.RISK.search(content)
        or any(m in content for m in ("<|channel>", "<channel|>", "<|tool_call>", "<turn|>"))
    ):
        raise Incompatible("out-of-scope content or source special-token collision")
    msgs = [{"role": "system", "content": WIRE["system"]}, {"role": "user", "content": WIRE["user_prefix"] + issue}]
    target = []
    covered = 0
    complete = False
    edits = []
    tests = []
    test_success = []
    tools = Counter()
    reason = "source exhausted"
    i = 2
    model_patch = row["metadata"]["model_patch"]["patch"] or ""
    patch_paths = set(re.findall(r"^\+\+\+ b/([^\n\t]+)", model_patch, re.M))
    while i < len(ms):
        m = ms[i]
        source_calls = m.get("tool_calls") or []
        if m["role"] != "assistant" or not source_calls or (not mini and len(source_calls) != 1):
            reason = "unsupported action count or role"
            break
        if any(c["type"] != "function" for c in source_calls):
            reason = "unsupported action type"
            break
        if len({c["id"] for c in source_calls}) != len(source_calls):
            reason = "ambiguous action IDs"
            break
        thought = (m.get("reasoning_content") or "").strip()
        visible = (m.get("content") or "").strip().replace(root, "/testbed")
        if "/workspace/" in visible or UNAVAILABLE.search(visible):
            reason = "visible content depends on unavailable source tool or workspace"
            break
        # mini-SWE-agent executes the action array serially, then formats results by
        # zipping with that same array. Its raw HF projection omits tool_call_id on
        # observations. Require the complete adjacent block and match by position.
        stop = min(len(ms), i + len(source_calls) + 1)
        observations = ms[i + 1 : stop]
        actions = []
        try:
            for j, call in enumerate(source_calls):
                fname = call["function"]["name"]
                pars = json.loads(call["function"]["arguments"])
                if (
                    fname == "finish"
                    and len(source_calls) == 1
                    and i == len(ms) - 1
                    and set(pars) == {"message"}
                    and isinstance(pars["message"], str)
                ):
                    actions.append((call["id"], "finish", pars, None, None))
                    continue
                if (
                    len(observations) != len(source_calls)
                    or any(z["role"] != "tool" or not isinstance(z["content"], str) for z in observations)
                    or (stop < len(ms) and ms[stop]["role"] == "tool")
                ):
                    raise Incompatible("missing or ambiguous source observation block")
                raw = observations[j]["content"]
                if fname == ("bash" if mini else "execute_bash"):
                    native, pars, rc, obs = shell_action(pars, raw, root, mini)
                elif not mini and fname == "str_replace_editor":
                    native, pars, rc, obs = read_view(pars, raw, root)
                else:
                    raise Incompatible("unsupported source tool")
                actions.append((call["id"], native, pars, rc, obs))
        except (Incompatible, json.JSONDecodeError) as exc:
            reason = str(exc)
            break
        msg = {
            "role": "assistant",
            "content": visible,
            "tool_calls": [
                {"id": tid, "type": "function", "function": {"name": name, "arguments": pars}}
                for tid, name, pars, _, _ in actions
            ],
        }
        if thought and not UNAVAILABLE.search(thought) and "/workspace/" not in thought.replace(root, "/testbed"):
            msg["reasoning"] = thought.replace(root, "/testbed")
            target.append(covered)
        msgs.append(msg)
        for tid, name, pars, rc, obs in actions:
            tools[name] += 1
            if name == "finish":
                complete = True
                reason = "source finish"
                continue
            cmd = pars.get("command", "")
            if rc == 0 and REPAIR.search(cmd) and any(f in cmd for f in patch_paths):
                edits.append(covered)
            if TEST.search(cmd):
                tests.append(covered)
                if rc == 0:
                    test_success.append(covered)
            if len(obs) > CAP:
                obs = obs[: CAP // 2] + "\n...[output truncated]...\n" + obs[-CAP // 2 :]
            msgs.append({"role": "tool", "name": name, "tool_call_id": tid, "content": f"Exit code: {rc}\n{obs}"})
        covered += 1
        if complete:
            break
        i = stop
    if not target:
        raise Incompatible("no compatible genuine reasoning target")
    # A final observed action may be a legitimate training target without a subsequent model call.
    text_bytes = sum(len(str(m).encode()) for m in msgs)
    if text_bytes > 320_000:
        raise Incompatible("oversized source prefix")
    instance = row["instance_id"]
    entry = {
        "domain": "software",
        "source": "nvidia_open_swe_traces",
        "id": row["trajectory_id"],
        "instance_id": instance,
        "group": old.issue_key(issue),
        "revision": REV,
        "messages": msgs,
        "tools": WIRE["tools"],
        "supervised_assistant_turns": target,
        "source_shard": shard_idx,
        "source_row": index,
        "source_native_turns": turns,
        "compatible_turns": covered,
        "complete_compatible_episode": complete,
        "compatibility_stop": reason,
        "source_resolved": True,
        "repo": row["repo"],
        "repo_license": row["license"],
        "dataset_license": "CC-BY-4.0",
        "upstream_task_dataset": "nebius/SWE-rebench-V2",
        "compatible_action_counts": dict(tools),
        "upstream_harness": ("mini-swe-agent" if mini else "OpenHands"),
        "teacher_model": teacher["name"],
        "source_subset": MINI_SUB if mini else SUB,
        "supervised_edit_turns": sorted(set(target) & set(edits)),
        "supervised_test_turns": sorted(set(target) & set(tests)),
        "supervised_passing_test_turns": sorted(set(target) & set(test_success)),
    }
    return issue, entry


def heldout():
    blocked = old.Requests()
    ids = set()
    edits = set()
    groups = set()
    counts = Counter()

    def add(r):
        ids.add(r["instance_id"].casefold())
        blocked.add(r["problem_statement"])
        groups.add(old.issue_key(r["problem_statement"]))
        if patch := old.edit_key(r["patch"]):
            edits.add(patch)

    for row in old.read_rows("swe_verified", ["instance_id", "problem_statement", "patch"]):
        add(row)
        counts["verified"] += 1
    reserve = set(json.loads((PHASE / "sft-6400-parts/software-rl-reservation.json").read_text())["ids"])
    for row in old.read_rows("swe_rl", ["instance_id", "problem_statement", "patch"]):
        if row["instance_id"] in reserve:
            add(row)
            counts["smith_rl"] += 1
    gym = next((RECORD / "sources/swe_gym_rl").glob("*/data/*.parquet"))
    old.verify_file(gym, "60569cea74bb281f7a5579467436a2bc1932c6e0c5f2f7fa0d084392abd9ad97")
    for batch in pq.ParquetFile(gym).iter_batches(
        batch_size=32, columns=["instance_id", "problem_statement", "patch"]
    ):
        for row in batch.to_pylist():
            add(row)
            counts["gym_full"] += 1
    for row in map(json.loads, (PHASE / "sft-6400-parts/software.jsonl").open()):
        ids.add(row["instance_id"].casefold())
        groups.add(row["group"])
        if text := prev.issue_of(row["messages"]):
            blocked.add(text)
    groups.update(old.pilot_groups("swe_smith", "swe_gym"))
    candidates = {
        json.loads(s)["instance_id"].casefold()
        for s in (PHASE / "swe-rl-provisional/candidate-ids.jsonl").read_text().splitlines()
    }
    if candidates - ids or counts["smith_rl"] != 3000 or counts["verified"] != 500:
        raise ValueError("Incomplete held-out coverage")
    counts["provisional_ids_checked"] = len(candidates)
    return blocked, ids, edits, groups, counts


def write(path, records):
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(f.name, path)


def prepare(limit):
    old.verify_file(WIRE_PATH, WIRE_SHA)
    old.verify_file(Path(__file__).parent / "agents/swe_openhands_sdk.py", WIRE["controller_sha256"])
    blocked, ids, patches, groups, coverage = heldout()
    rejected = Counter()
    candidates = []
    subset_shards = [(False, idx) for idx in range(len(SHAS))] + [(True, idx) for idx in range(len(MINI_SHAS))]
    for mini, idx in subset_shards:
        path = shard(idx, mini)
        i = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8):
            for r in batch.to_pylist():
                j = i
                i += 1
                try:
                    issue, entry = parse_row(r, idx, j, mini)
                except Incompatible as e:
                    rejected[str(e)] += 1
                    continue
                except (TypeError, KeyError, ValueError) as exc:
                    rejected["malformed source record: " + type(exc).__name__] += 1
                    continue
                ks = {
                    old.edit_key(r["metadata"][field]["patch"] or "") for field in ("reference_patch", "model_patch")
                } - {""}
                if (
                    entry["instance_id"].casefold() in ids
                    or entry["group"] in groups
                    or patches & ks
                    or blocked.matches(issue)
                ):
                    rejected["overlap with protected sources"] += 1
                    continue
                candidates.append((entry, issue, ks))
        print(f"Scanned {path}; {len(candidates)} candidate prefixes.", flush=True)
    # Prefer actual completed episodes, executed repair patterns, test invocations and diverse tool interactions.
    candidates.sort(
        key=lambda z: (
            not z[0]["complete_compatible_episode"],
            not z[0]["supervised_edit_turns"],
            not z[0]["supervised_test_turns"],
            "read_file" not in z[0]["compatible_action_counts"],
            -min(15, len(z[0]["supervised_assistant_turns"])),
            old.rank(z[0]["id"]),
        )
    )
    selected = []
    for e, issue, ks in candidates:
        key = e["instance_id"].casefold()
        if key in ids or e["group"] in groups or patches & ks or blocked.matches(issue):
            continue
        ids.add(key)
        groups.add(e["group"])
        patches.update(ks)
        blocked.add(issue)
        selected.append(e)
        if len(selected) == limit:
            break
    OUT.mkdir(exist_ok=True, parents=True)
    sft_native_swe_edits.attach(selected, shard)
    write(OUT / "software.jsonl", selected)
    audit = {
        "source": REPO,
        "revision": REV,
        "subsets": {SUB: SHAS, MINI_SUB: MINI_SHAS},
        "license": "CC-BY-4.0",
        "attribution": "NVIDIA Open-SWE-Traces (Ahmad et al., 2026); modifications: native schema, filtered prefixes and workspace path mapping.",
        "source_url": f"https://huggingface.co/datasets/{REPO}/tree/{REV}/data",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "primary_paper": "https://aclanthology.org/2026.findings-emnlp.131/",
        "upstream_execution_order": "https://github.com/SWE-agent/mini-swe-agent/blob/25941c89cfbc91eb40b3f8756348c91d9977d57e/src/minisweagent/agents/default.py",
        "upstream_tool_id_pairing": "https://github.com/SWE-agent/mini-swe-agent/blob/25941c89cfbc91eb40b3f8756348c91d9977d57e/src/minisweagent/models/utils/actions_toolcall.py",
        "schema_sha256": WIRE_SHA,
        "coverage": dict(coverage),
        "source_filters": dict(rejected),
        "n_candidates": len(candidates),
        "selected": len(selected),
        "complete": sum(r["complete_compatible_episode"] for r in selected),
        "selected_targets": sum(len(r["supervised_assistant_turns"]) for r in selected),
        "per_harness": dict(Counter(r["upstream_harness"] for r in selected)),
        "with_supervised_edit": sum(bool(r["supervised_edit_turns"]) for r in selected),
        "with_supervised_passing_test": sum(bool(r["supervised_passing_test_turns"]) for r in selected),
        "with_observed_resolved_diff": sum(bool(r["observed_resolved_diff_turns"]) for r in selected),
        "with_supervised_test": sum(bool(r["supervised_test_turns"]) for r in selected),
        "source_stop_reasons": dict(Counter(r["compatibility_stop"] for r in selected)),
        "tool_calls": dict(sum((Counter(r["compatible_action_counts"]) for r in selected), Counter())),
        "repo_licenses": dict(Counter(r["repo_license"] for r in selected)),
        "limitations": "Source success applies to full upstream episodes only. Prefixes stop at incompatible action/observation, never replay unseen suffix. Captured stdout omits unavailable trailing whitespace. No shell was run and edit-pattern counters do not independently establish a repaired issue.",
        "output_sha256": hashlib.sha256((OUT / "software.jsonl").read_bytes()).hexdigest(),
    }
    write(OUT / "software-audit.json", [audit])
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=400)
    args = ap.parse_args()
    if not 1 <= args.limit <= 400:
        ap.error("limit must be 1..400")
    prepare(args.limit)
