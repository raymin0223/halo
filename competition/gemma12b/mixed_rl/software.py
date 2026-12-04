"""Build the private, pinned SWE maintenance pool and its held-out overlap audit."""

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import pyarrow as pa
import pyarrow.parquet as pq
import requests

from competition.gemma12b import sft_software_support_6400 as policy
from competition.gemma12b import sft_software_support_rows as prior
from competition.gemma12b.mixed_rl import software_gym
from competition.gemma12b.mixed_rl.software_reward import asset_dir, has_controls, native_inputs

ROOT = Path(__file__).resolve().parents[3]
PHASE = ROOT / "private_record/phase1"
SOURCE = ROOT / "private_record/sources"
OUT = PHASE / "mixed-rl/software"
INVENTORY = PHASE / "swe-rl-provisional"
GYM_AUDIT_REV = "faf31c3d3b9147909304983cee0392645ff90518"
GYM_AUDIT_SHA = "9964b9848005bec8d468ce5ee51521788a5ca51e8af70ffa44ba26ebd8fd13b0"
GYM_ORIGINAL_REV = "bb94ed9e39bbeb96a7fcbfb533b80f25a7fd59cb"
INVENTORY_SHA = "41f74d786e46d18fe9318f62a441c31e45ae54e639fe6611d17bea13c2eded77"
CONTROL = PHASE / "jobs/smith-prettytable-grader-20261204"
# Limit unattended repository work to ordinary, local library maintenance.
PROJECTS = set(
    """
pandas mypy modin dask prettytable python-pptx python-docx pydantic astroid sqlfluff pydicom pygments deepdiff
patsy sunpy gpxpy parso glom click pypika sqlparse bokeh arrow alive-progress roaring voluptuous pdfplumber mido
funcy charset_normalizer radon flake8 typeguard stackprinter textdistance python-slugify line_profiler
string2string marshmallow qrcode python-qrcode hydra scikit-learn sympy numpy scipy matplotlib xarray regex
monai dvc pdfminer.six trio nikola mistune feedparser pyquery soupsieve django-money python-pinyin tenacity
tinydb yamllint langdetect isodate inflect pipdeptree autograd parsimonious monkeytype grafanalib exceptiongroup
tomli python-json-logger gtts schema go-critic bleve word_cloud pyparsing squirrel parse result python-string-similarity
freezegun dataset iniconfig schedule color hjson-go fvcore thefuzz python-readability dominate cookiecutter
icecream bitset termcolor flashtext python-colorlog records usaddress uiprogress addict bigcache ristretto
tabulate openpyxl tqdm pytz rich attrs boltons python-dateutil dateutil faker jsonschema python-jsonschema
python-markdownify tablib astropy sphinx seaborn black yapf isort streamlit toolz spacy sqlglot
""".split()
)
SENSITIVE = re.compile(
    r"\b(?:securit\w*|cwe(?:[-_]\d+)?|payload injection|poison(?:ing)?|exfiltrat\w*|"
    r"rce|symlink attack|untrusted|adversari\w*|backdoor|malformed packet|credential\w*|"
    r"command execution|arbitrary command|remote command|exploit\w*|attack(?:er|s|ing)?|"
    r"buffer overread|memory corruption|heap overflow|access violation|segmentation fault)\b",
    re.I,
)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_jsonl(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def prompt_of(messages):
    first = next(m["content"] for m in messages if m["role"] == "user")
    if isinstance(first, list):
        first = "\n".join(x["text"] for x in first if x.get("type") == "text")
    match = policy.ISSUE.search(first)
    if match:
        return match[1].strip()
    if first.startswith("Fix the following issue in the isolated repository."):
        header, sep, issue = first.partition("\n\n")
        if not sep or not issue.strip():
            raise ValueError("Malformed native SFT issue wrapper")
        return issue.strip()
    return first.strip()


def save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        stream.write(payload)
    Path(stream.name).replace(path)


def repo_name(repo):
    tail = repo.rsplit("/", 1)[-1].lower()
    return tail.split("__", 1)[-1].rsplit(".", 1)[0] if "__" in tail else tail


def test_ids(value):
    tests = json.loads(value) if isinstance(value, str) else value
    if not isinstance(tests, list) or not all(isinstance(t, str) and t.strip() for t in tests):
        raise ValueError("Malformed required-test list")
    return tests


def protected(meta):
    ids, changes = set(), set()
    index = prior.Requests()
    counts = Counter()
    for rel in meta["inputs_sha256"]:
        if "/swe_verified/" not in rel:
            continue
        for row in pq.read_table(ROOT / rel, columns=["instance_id", "patch", "problem_statement"]).to_pylist():
            ids.add(row["instance_id"])
            changes.add(prior.edit_key(row["patch"]))
            index.add(row["problem_statement"])
            counts["verified"] += 1
    if counts["verified"] != 500:
        raise ValueError("Incomplete Verified holdout")
    native_groups = {
        r["group"] for r in read_jsonl(PHASE / "sft-native-app6k/provenance.jsonl") if r["domain"] == "software"
    }
    found = set()
    for parts in ("sft-6400-parts", "sft-native-parts"):
        for r in read_jsonl(PHASE / parts / "software.jsonl"):
            ids.add(r["instance_id"])
            index.add(prompt_of(r["messages"]))
            counts[parts] += 1
            if parts == "sft-native-parts":
                found.add(r["group"])
    if not native_groups.issubset(found):
        raise ValueError("Current software SFT has unindexed groups")
    counts["active_native_software_groups"] = len(native_groups)
    pilot = {r["group"] for r in read_jsonl(PHASE / "sft-provenance.jsonl") if r["source"] in ("swe_smith", "swe_gym")}
    for path in sorted((PHASE / "sft").glob("*/data-*.arrow")):
        with pa.memory_map(str(path)) as stream:
            for batch in pa.ipc.open_stream(stream):
                for group, messages in zip(
                    batch.column("group").to_pylist(), batch.column("messages").to_pylist(), strict=True
                ):
                    if group in pilot:
                        index.add(prompt_of(json.loads(messages)))
                        counts["pilot_software"] += 1
    if counts["pilot_software"] < len(pilot):
        raise ValueError("Incomplete pilot scan")
    return ids, changes, index, counts


def public_gym_audit():
    path = SOURCE / "swe_gym_external_audit" / GYM_AUDIT_REV / "audit_records.jsonl"
    if not path.exists():
        url = f"https://huggingface.co/datasets/Arist12/SWE-Gym-Verified/resolve/{GYM_AUDIT_REV}/data/audit_records.jsonl"
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != GYM_AUDIT_SHA:
            raise ValueError("Unexpected SWE-Gym external audit checksum")
        save(path, response.content.decode())
    prior.verify_file(path, GYM_AUDIT_SHA)
    return {r["instance_id"]: r for r in read_jsonl(path)}


def measure_gym(env, external):
    if env["dataset_revision"] != GYM_ORIGINAL_REV:
        raise ValueError("External audit refers to a different upstream revision")
    record = external.get(env["instance_id"])
    if record is None:
        return None
    if record["repo"] != env["repo"]:
        raise ValueError("Repository mismatch in external difficulty audit")
    env["external_audit"] = {
        "revision": GYM_AUDIT_REV,
        "decision": record["decision"],
        "removal_stage": record["removal_stage"],
        "fn_verdict": record["fn_verdict"],
    }
    attempts = record["base_resolved_of_8_original"]
    if attempts is None:
        return None
    dropped = record["p2p_dropped_original"] or []
    # The authors' Orig split sometimes removed P2P tests that failed on their gold patch.
    return {
        "kind": "external_original_pass_count",
        "successes": attempts,
        "attempts": 8,
        "model": "Qwen3.5-9B",
        "max_tool_calls": 80,
        "variant": "original",
        "same_required_test_list": not dropped,
        "external_p2p_dropped": len(dropped),
        "source": "Arist12/SWE-Gym-Verified",
        "revision": GYM_AUDIT_REV,
    }


def build():
    inventory_path = INVENTORY / "candidate-ids.jsonl"
    meta = json.loads((INVENTORY / "metadata.json").read_text())
    if not sha(inventory_path) == meta["candidate_sha256"] == INVENTORY_SHA:
        raise ValueError("Inventory fingerprint changed")
    for name, expected in meta["inputs_sha256"].items():
        prior.verify_file(ROOT / name, expected)
    addresses = defaultdict(dict)
    for row in read_jsonl(inventory_path):
        addresses[row["source_file"]][row["source_row"]] = row
    held_ids, held_edits, held, counts = protected(meta)
    fixtures = json.loads((CONTROL / "ordered-gate-results.json").read_text())
    if not fixtures["complete"] or [c["native_status"]["resolved"] for c in fixtures["cases"]] != [False, True]:
        raise ValueError("PrettyTable fixture controls incomplete")
    external = public_gym_audit()
    difficulty = Counter()
    seen = prior.Requests()
    reasons, kept, statuses = Counter(), Counter(), Counter()
    out, quarantined = [], []
    for filename, indexed in sorted(addresses.items()):
        source_path = SOURCE / filename
        file = pq.ParquetFile(source_path)
        columns = ["instance_id", "repo", "problem_statement", "patch", "FAIL_TO_PASS", "PASS_TO_PASS"]
        columns.extend(x for x in ("image_name", "base_commit", "test_patch") if x in file.schema_arrow.names)
        offset = 0
        for batch in file.iter_batches(batch_size=128, columns=columns):
            ix = [i for i in range(batch.num_rows) if offset + i in indexed]
            for i, data in zip(ix, batch.take(pa.array(ix, type=pa.int32())).to_pylist(), strict=True):
                row = indexed[offset + i]
                iid = row["instance_id"]
                if iid != data["instance_id"]:
                    raise ValueError("Source row identity mismatch")
                prompt = data["problem_statement"].strip()
                f2p, p2p = (test_ids(data[key]) for key in ("FAIL_TO_PASS", "PASS_TO_PASS"))
                scope = "\n".join([prompt, data["patch"] or "", data.get("test_patch") or "", *f2p])
                if repo_name(data["repo"]) not in PROJECTS:
                    reasons["outside_reviewed_maintenance_projects"] += 1
                elif any(p.search(scope) for p in (SENSITIVE, prior.SECURITY, policy.RISK, policy.SECURITY_SCOPE)):
                    reasons["sensitive_scope"] += 1
                elif not prompt or not f2p or not p2p:
                    reasons["incomplete_task_or_test_lists"] += 1
                elif iid in held_ids or prior.edit_key(data["patch"]) in held_edits or held.matches(prompt):
                    reasons["protected_id_text_edit_or_near_duplicate"] += 1
                elif seen.matches(prompt):
                    reasons["within_pool_near_duplicate"] += 1
                else:
                    controlled = (asset_dir(iid) / "controls.json").exists() and has_controls(iid)
                    if row["source"] == "swe_gym":
                        controlled = software_gym.has_controls(iid)
                    status = "native_controls_passed" if controlled else "native_controls_pending"
                    env = {
                        "instance_id": iid,
                        "dataset_revision": row["dataset_revision"],
                        "source_file": filename,
                        "source_row": row["source_row"],
                        "repo": data["repo"],
                        "fixture_status": status,
                        "f2p_count": len(f2p),
                        "p2p_count": len(p2p),
                    }
                    for key in ("image_name", "base_commit"):
                        if data.get(key):
                            env[key] = data[key]
                    measurement = measure_gym(env, external) if row["source"] == "swe_gym" else None
                    env["upstream_difficulty"] = measurement
                    public = external.get(iid, {}) if row["source"] == "swe_gym" else {}
                    # All removed tasks have a recorded environment/issue/false-negative defect.
                    # The measurement-stage 8/8 subset also has an FN verdict; success rate alone never excludes.
                    defect = None
                    if public.get("p2p_dropped_original"):
                        defect = "required_p2p_fails_external_gold"
                    elif public.get("removal_stage") or public.get("fn_verdict") == "fn_confirmed":
                        defect = "original_" + (public.get("removal_stage") or "fn_confirmed")
                    if defect:
                        quarantined.append(
                            {
                                "domain": "software",
                                "source": row["source"],
                                "id": iid,
                                "prompt": prompt,
                                "env": env,
                                "quarantine_reason": defect,
                            }
                        )
                        reasons["external_original_issue_or_grading_defect"] += 1
                        continue
                    if measurement:
                        category = (
                            "original_same_tests" if measurement["same_required_test_list"] else "original_dropped_p2p"
                        )
                        difficulty[category] += 1
                    if controlled and row["source"] == "swe_smith":
                        pin = native_inputs(iid)[1]
                        env.update({key: pin[key] for key in ("agent_base_commit", "base_commit", "image_id")})
                    seen.add(prompt)
                    out.append(
                        {"domain": "software", "source": row["source"], "id": iid, "prompt": prompt, "env": env}
                    )
                    kept[row["source"]] += 1
                    statuses[status] += 1
            offset += batch.num_rows
    out.sort(key=lambda r: r["id"])
    save(OUT / "tasks.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    save(OUT / "quarantined.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in quarantined))
    audit = {
        "quarantined_by_reason": Counter(r["quarantine_reason"] for r in quarantined),
        "quarantined_sha256": sha(OUT / "quarantined.jsonl"),
        "inventory_sha256": INVENTORY_SHA,
        "inventory_rows": sum(map(len, addresses.values())),
        "kept": kept,
        "excluded": reasons,
        "external_difficulty_coverage": difficulty,
        "external_gym_audit_sha256": GYM_AUDIT_SHA,
        "fixture_status": statuses,
        "protected": counts,
        "near_duplicate_rule": "Exact normalized text or Jaccard >= 0.8 on word 5-grams for issues of 10+ words.",
        "tasks_sha256": sha(OUT / "tasks.jsonl"),
        "prior_verification_sha256": sha(INVENTORY / "verification.json"),
        "sft_protected_sha256": {
            name: sha(PHASE / name)
            for name in ("sft-native-parts/software.jsonl", "sft-native-app6k/provenance.jsonl")
        },
        "native_control_evidence_sha256": sha(CONTROL / "ordered-gate-results.json"),
    }
    if sum(kept.values()) + sum(reasons.values()) != audit["inventory_rows"]:
        raise ValueError("Incomplete inventory coverage")
    save(OUT / "audit.json", json.dumps(audit, indent=2, sort_keys=True) + "\n")
    print(json.dumps(audit, indent=2))  # noqa: T201


if __name__ == "__main__":
    build()
