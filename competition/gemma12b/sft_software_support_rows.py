"""Select successful maintenance trajectories and correct AReaL targets for main SFT, and reserve their RL splits."""

import argparse
import hashlib
import json
import os
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import pyarrow.parquet as pq
from transformers import AutoProcessor

from competition.gemma12b.agents import support as tau
from competition.gemma12b.sft_thinking import training_processor

ROOT = Path(__file__).resolve().parents[2]
PHASE = ROOT / "private_record/phase1"
DATA = ROOT / "private_record/sources"
META = json.loads((Path(__file__).parent / "sources.json").read_bytes())
OUT = PHASE / "sft-main-parts"
BUDGET = 32768
SECURITY = re.compile(
    r"\b(?:CVE(?:-\d+)?|vulnerabilit\w*|exploits?|exploitation|remote code execution|"
    r"arbitrary code execution|malware|ransomware|privilege escalation|"
    r"(?:shell|command|code|SQL|template) injection|directory traversal|path traversal|"
    r"cross.site (?:scripting|request forgery)|XSS|CSRF|SSRF|denial.of.service|"
    r"authentication bypass|security bypass|credential theft|buffer overflow|use.after.free)\b",
    re.I,
)
CHANGES = ("cancel_", "modify_", "update_", "exchange_", "return_", "book_", "send_")


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def rank(text):
    return digest("main-sft-42/" + str(text))


def issue_key(issue):
    return digest(tau.normalized(issue))


def edit_key(patch):
    changes = [
        line.rstrip()
        for line in patch.splitlines()
        if line.startswith(("+", "-")) and not line.startswith(("+++", "---"))
    ]
    return digest("\n".join(changes)) if changes else ""


def verify_file(path, expected_sha):
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if actual != expected_sha:
        raise ValueError(f"Source payload no longer matches the pinned SHA-256 ({path.name}).")


def mutations(actions):
    return {
        (action["name"], json.dumps(action.get("arguments"), sort_keys=True, separators=(",", ":")))
        for action in actions
        if action["name"].startswith(CHANGES)
    }


def scored_mutations(task):
    criteria = task["evaluation_criteria"]
    if isinstance(criteria, str):
        criteria = json.loads(criteria)
    return mutations(criteria.get("actions") or [])


def read_rows(source, columns=None):
    for rel in sorted(META[source]["files"]):
        if rel.endswith(".parquet"):
            verify_file(DATA / source / rel, META[source]["files"][rel]["sha256"])
            for batch in pq.ParquetFile(DATA / source / rel).iter_batches(batch_size=32, columns=columns):
                yield from batch.to_pylist()


def save(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=OUT, delete=False) as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    Path(f.name).replace(OUT / name)


def text_length(renderer, messages, tools=None):
    rendered = renderer.apply_chat_template(messages, tools=tools, tokenize=False)
    return len(renderer.tokenizer(rendered, add_special_tokens=False)["input_ids"])


def pilot_groups(*sources):
    return {
        r["group"]
        for line in (PHASE / "sft-provenance.jsonl").read_text().splitlines()
        if (r := json.loads(line))["source"] in sources
    }


class Requests:
    """Exact and >=0.8 Jaccard overlap over word 5-grams, as used in the τ² holdout audit."""

    def __init__(self):
        self.exact = set()
        self.postings = defaultdict(list)
        self.sizes = []

    def add(self, text):
        self.exact.add(tau.normalized(text))
        grams = tau.phrases(text)
        idx = len(self.sizes)
        for gram in grams:
            self.postings[gram].append(idx)
        self.sizes.append(len(grams))

    def matches(self, text):
        if tau.normalized(text) in self.exact:
            return True
        grams = tau.phrases(text)
        hits = Counter(i for g in grams for i in self.postings.get(g, ()))
        return any(5 * v >= 4 * (len(grams) + self.sizes[i] - v) for i, v in hits.items())


def software(renderer):
    blocked = Requests()
    exclude_ids, exclude_edits = set(), set()
    for r in read_rows("swe_verified", ["instance_id", "problem_statement", "patch"]):
        blocked.add(r["problem_statement"])
        exclude_ids.add(r["instance_id"])
        exclude_edits.add(edit_key(r["patch"]))
    seen = pilot_groups("swe_smith", "swe_gym")
    selected, source_info = [], {}
    for src, quota in (("swe_smith", 850), ("swe_gym", 150)):
        candidates = []
        for i, r in enumerate(read_rows(src)):
            turns = r["messages"]
            if not r.get("resolved", True) or turns[-1]["role"] != "assistant":
                continue
            user = next((m["content"] for m in turns if m["role"] == "user"), "")
            match = re.search(r"<pr_description>(.*?)</pr_description>", user, re.I | re.S)
            if not match:
                continue
            issue = match[1].strip()
            instance = r.get("instance_id")
            patch = edit_key(r.get("patch") or "")
            group = issue_key(issue)
            if (
                group in seen
                or instance in exclude_ids
                or (patch and patch in exclude_edits)
                or blocked.matches(issue)
            ):
                continue
            assistant = [m["content"] for m in turns if m["role"] == "assistant"]
            if len(assistant) < 3 or SECURITY.search(issue) or SECURITY.search("\n".join(assistant)):
                continue
            chatbytes = sum(len(m["content"].encode()) for m in turns)
            if chatbytes > 165000:
                continue
            ident = r.get("traj_id") or digest(json.dumps(turns, ensure_ascii=False, separators=(",", ":")))
            tests = any(
                re.search(r"\b(?:pytest|unittest|tox|runtests|run_tests|test suite)\b", t, re.I) for t in assistant
            )
            candidates.append(
                ((not tests, chatbytes > 85000, rank(ident)), issue, instance or group, group, ident, i, patch, turns)
            )
        count = 0
        for _, issue, instance, group, ident, i, patch, turns in sorted(candidates):
            if (
                group in seen
                or instance in exclude_ids
                or (patch and patch in exclude_edits)
                or blocked.matches(issue)
            ):
                continue
            length = text_length(renderer, turns)
            if length > BUDGET:
                continue
            row = {
                "source": src,
                "id": ident,
                "group": group,
                "instance_id": instance,
                "revision": META[src]["revision"],
                "messages": turns,
                "evidence": "resolved=true in SWE-smith" if src == "swe_smith" else "SWE-Gym train.success.oss split",
                "source_row": i,
                "source_rendered_length": length,
            }
            selected.append(row)
            source_info[instance] = (issue, patch)
            seen.add(group)
            exclude_ids.add(instance)
            blocked.add(issue)
            if patch:
                exclude_edits.add(patch)
            count += 1
            if count == quota:
                break
        if count != quota:
            raise ValueError(f"{src}: only {count} eligible successful trajectories")
    # The 59,136 SWE-smith instances are the candidate universe. Hold out 3,000 actual RL issues after SFT.
    candidates = []
    for r in read_rows("swe_rl", ["instance_id", "problem_statement", "patch"]):
        instance, issue = r["instance_id"], r["problem_statement"]
        key = edit_key(r["patch"])
        if instance in source_info and key:
            exclude_edits.add(key)
        candidates.append((rank(instance), instance, issue, key))
    rl = []
    for _, instance, issue, patch in sorted(candidates):
        if (
            instance in exclude_ids
            or (patch and patch in exclude_edits)
            or issue_key(issue) in seen
            or SECURITY.search(issue)
            or blocked.matches(issue)
        ):
            continue
        rl.append(instance)
        exclude_ids.add(instance)
        seen.add(issue_key(issue))
        blocked.add(issue)
        if patch:
            exclude_edits.add(patch)
        if len(rl) == 3000:
            break
    if len(rl) != 3000:
        raise ValueError("Could not reserve 3,000 distinct SWE RL issues")
    save(
        "software-rl-reservation.json",
        [{"source": "swe_rl", "revision": META["swe_rl"]["revision"], "ids": sorted(rl)}],
    )
    save("software.jsonl", selected)
    return selected


def load_schemas():
    env = {**os.environ, "TAU2_DATA_DIR": str(tau.UPSTREAM / "data"), "LITELLM_LOCAL_MODEL_COST_MAP": "True"}
    code = (
        "from tau2.registry import registry\nimport json\nprint(json.dumps({d:[t.openai_schema for t in "
        "registry.get_env_constructor(d)().get_tools()] for d in ('airline','retail','telecom')}))"
    )
    path = PHASE / "agent-envs/tau2-venv/bin/python"
    raw = subprocess.check_output([path, "-c", code], env=env, text=True)
    return json.loads(raw.splitlines()[-1])


def dialog(m):
    did = str(m["source_dialog_id"])
    domain = "telecom" if did.isdigit() and "task_id" in m else did.split("_")[0]
    return domain, did


def parent(task):
    return task.split("[PERSONA:")[0]


def faults(row):
    return frozenset(
        (a["env_type"], a["func_name"])
        for a in row["initial_state"]["initialization_actions"]
        if a["func_name"] != "set_user_info"
    )


def customer_turns(r):
    messages = []
    pending = []
    for i, original in enumerate([*r["messages"], r["answer"]]):
        role = original["role"]
        m = {"role": role, "content": original.get("content") or ""}
        if role in ("user", "assistant"):
            pending = []
            if role == "assistant" and (reason := original.get("reasoning") or original.get("thinking")):
                m["reasoning"] = reason
            if calls := original.get("tool_calls"):
                m["tool_calls"] = []
                for j, tool in enumerate(calls):
                    function = tool.get("function", tool)
                    name = function["name"]
                    arguments = function.get("arguments") or {}
                    if isinstance(arguments, str):
                        arguments = json.loads(arguments)
                    if not isinstance(arguments, dict):
                        raise ValueError("Tool arguments are not a JSON object")
                    cid = tool.get("id") or f"call_{i}_{j}"
                    m["tool_calls"].append(
                        {"id": cid, "type": "function", "function": {"name": name, "arguments": arguments}}
                    )
                    pending.append((name, cid))
        if role == "tool":
            hit = next(
                (
                    k
                    for k, (n, c) in enumerate(pending)
                    if (
                        c == original["tool_call_id"]
                        if original.get("tool_call_id")
                        else n == original["name"]
                        if original.get("name")
                        else True
                    )
                ),
                None,
            )
            if hit is None:
                raise ValueError("Tool response without matching call")
            m["name"], m["tool_call_id"] = pending.pop(hit)
        messages.append(m)
    return messages


def support(renderer, *, quotas=None, existing=(), accept=None, write_outputs=True):
    tokenizer = renderer.tokenizer
    for rel, spec in META["tau_sft"]["files"].items():
        verify_file(DATA / "tau_sft" / rel, spec["sha256"])
    verify_file(DATA / "tau_sft/tau2_rl_train.jsonl", tau.RL_SHA)
    if subprocess.check_output(["git", "-C", tau.UPSTREAM, "rev-parse", "HEAD"], text=True).strip() != tau.REV:
        raise ValueError("The official tau2 task and schema checkout has a different revision.")
    blocked_actions = defaultdict(set)
    rejected = Counter()
    domains = ("airline", "retail", "telecom")
    if quotas is None:
        quotas = dict(zip(domains, (334, 333, 333), strict=True))
    old_ids = {row["id"] for row in existing}
    old_dialogs = {row["source_dialog_id"] for row in existing}
    old_targets = {
        (row["group"], digest(json.dumps(row["messages"][-1], sort_keys=True, ensure_ascii=False))) for row in existing
    }
    held = {d: Requests() for d in domains}
    blocked_faults = set()
    blocked_tasks = set()
    known_faults = {}
    official = {}
    for d in domains:
        official[d] = {
            r["id"]: r for r in json.loads((tau.UPSTREAM / "data/tau2/domains" / d / "tasks.json").read_bytes())
        }
    for k, r in official["telecom"].items():
        known_faults[parent(k)] = faults(r)
    panels = [json.loads((PHASE / "agent-panels" / p).read_bytes()) for p in ("compare.json", "blind_final.json")]
    for panel in panels:
        for key in panel["support"]:
            d = key["domain"]
            k = key["task_id"]
            r = official[d][k]
            if d == "telecom":
                blocked_tasks.add(parent(k))
                blocked_faults.add(faults(r))
            else:
                held[d].add(r["user_scenario"]["instructions"]["reason_for_call"])
                blocked_actions[d].update(scored_mutations(r))
    rl_allowed = set(json.loads((PHASE / "tau2-rl-reservation.json").read_bytes())["allowed_after_eval_filter"])
    for line in (DATA / "tau_sft/tau2_rl_train.jsonl").open():
        r = json.loads(line)
        k = r["id"]
        d = k.split("_")[0]
        if k not in rl_allowed:
            continue
        if d == "telecom":
            blocked_faults.add(faults(r))
        else:
            held[d].add(r["user_scenario"]["instructions"]["reason_for_call"])
            blocked_actions[d].update(scored_mutations(r))
    path = DATA / "tau_sft/tau2_sft_train.jsonl"
    skip_pilot = pilot_groups("tau_sft")
    pool = defaultdict(lambda: defaultdict(list))
    check = {}
    with path.open("rb") as f:
        while True:
            off = f.tell()
            ln = f.readline()
            if not ln:
                break
            r = json.loads(ln)
            m = r["metadata"]
            if m.get("correct") != 1:
                continue
            d, did = dialog(m)
            reason = m.get("reason_for_call") or ""
            task = parent(m.get("task_id") or "")
            if did not in check:
                key = m.get("scenario_id") or reason or task
                eligible = issue_key(d + "/" + key) not in skip_pilot
                if d == "telecom":
                    eligible = (
                        eligible
                        and task in known_faults
                        and task not in blocked_tasks
                        and known_faults[task] not in blocked_faults
                    )
                else:
                    eligible = eligible and bool(reason) and not held[d].matches(reason)
                check[did] = eligible
            if check[did]:
                pool[d][did].append((int(m["turn_index"]), off))
    schemas = load_schemas()
    selected = []
    with path.open("rb") as f:
        for d in domains:
            count = 0
            seen_targets = old_targets.copy()
            candidates = []
            for did, offsets in pool[d].items():
                for depth, (turn, off) in enumerate(sorted(offsets, reverse=True)):
                    candidates.append((depth, (did in old_dialogs, rank(did)), did, turn, off))
            for _, __, did, turn, off in sorted(candidates):
                if f"{did}/{turn}" in old_ids:
                    continue
                f.seek(off)
                r = json.loads(f.readline())
                m = r["metadata"]
                try:
                    messages = customer_turns(r)
                    length = text_length(renderer, messages, schemas[d])
                except ValueError as exc:
                    rejected[str(exc)] += 1
                    continue
                if length > BUDGET:
                    continue
                if d != "telecom" and blocked_actions[d] & mutations(
                    tc["function"]
                    for msg in messages
                    if msg["role"] == "assistant"
                    for tc in msg.get("tool_calls", [])
                ):
                    rejected["matching held-out state change"] += 1
                    continue
                if messages[-1]["role"] != "assistant":
                    continue
                task = parent(m.get("task_id") or "")
                reason = m.get("reason_for_call") or ""
                group = issue_key(d + "/" + (task or reason))
                tg = digest(json.dumps(messages[-1], sort_keys=True, ensure_ascii=False))
                if (group, tg) in seen_targets:
                    continue
                # Verify native incremental prefix agrees with the whole-row rendered completion, allowing
                # the source's absent post-tool thought to close the empty channel supplied by the engine.
                kwargs = {"tools": schemas[d], "enable_thinking": True, "preserve_thinking": True, "tokenize": False}
                full = tokenizer.apply_chat_template(messages, **kwargs)
                before = tokenizer.apply_chat_template(messages[:-1], add_generation_prompt=True, **kwargs)
                prefix = before.removesuffix("<|channel>thought\n") if not messages[-1].get("reasoning") else before
                if not full.startswith(prefix):
                    continue
                # Raw agent APIs use all historical structured calls. User-side telecom tools are observations.
                allowed = {fn["function"]["name"] for fn in schemas[d]}
                if any(
                    tc["function"]["name"] not in allowed
                    for msg in messages
                    if msg["role"] == "assistant"
                    for tc in msg.get("tool_calls", [])
                ):
                    continue
                ordinal = sum(x["role"] == "assistant" for x in messages) - 1
                row = {
                    "source": "tau_sft",
                    "id": f"{did}/{turn}",
                    "group": group,
                    "domain": d,
                    "source_dialog_id": did,
                    "revision": META["tau_sft"]["revision"],
                    "messages": messages,
                    "tools": schemas[d],
                    "supervised_assistant_turns": [ordinal],
                    "evidence": "AReaL metadata.correct == 1",
                    "source_rendered_length": length,
                    "source_parent": task or m.get("scenario_id") or group,
                    "source_turn_index": turn,
                }
                if accept is not None and not accept(row):
                    continue
                selected.append(row)
                seen_targets.add((group, tg))
                count += 1
                if count == quotas[d]:
                    break
            if count != quotas[d]:
                raise ValueError(f"{d}: only {count} of {quotas[d]} eligible targets; {len(pool[d])} dialogs")
    if not write_outputs:
        return selected
    save(
        "support-rl-reservation.json",
        [
            {
                "source": "tau_sft",
                "revision": META["tau_sft"]["revision"],
                "ids": sorted(rl_allowed),
                "criteria": "Existing eval-filtered RL IDs retained. SFT excludes normalized and near-matching airline/retail requests and matching telecom fault signatures.",
            }
        ],
    )
    save("support.jsonl", selected)
    if rejected:
        print("Rejected candidate prefixes:", dict(rejected))  # noqa: T201
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=["software", "support"])
    args = parser.parse_args()
    model = ROOT / "private_record/models/gemma-4-12B-it"
    renderer = training_processor(AutoProcessor.from_pretrained(model, local_files_only=True))
    rows = (software if args.domain == "software" else support)(renderer)
    for key in sorted({r.get("domain", r["source"]) for r in rows}):
        group = [r for r in rows if r.get("domain", r["source"]) == key]
        lengths = sorted(r["source_rendered_length"] for r in group)
        print(  # noqa: T201
            key,
            len(group),
            len({r["group"] for r in group}),
            "source-rendered P50/max",
            lengths[len(lengths) // 2],
            lengths[-1],
        )


if __name__ == "__main__":
    main()
