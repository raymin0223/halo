"""Admit sampled student calls from a completed, depth-routed GRPO round."""

import hashlib
import math
from array import array
from dataclasses import dataclass

from competition.gemma12b.mixed_rl.pool import canonical, digest, verify_group
from competition.gemma12b.mixed_rl.routing import VERSION

SWE_TEST_TIMEOUT = "swe_test_timeout"
MISSING_RECEIPT = "missing_receipt"
MIN_GRADED_ROLLOUTS = 4


def policy_revision(path):
    """Identify the actual local actor weights and inference artifacts, independent of their mount point."""
    files = sorted(
        p
        for p in path.iterdir()
        if p.suffix in {".safetensors", ".py", ".jinja", ".json"} and p.name != "oprd_update.json"
    )
    if not any(p.suffix == ".safetensors" for p in files):
        raise ValueError(f"No student weight shards in {path}")
    hashes = {}
    for p in files:
        with p.open("rb") as stream:
            hashes[p.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return "sha256:" + hashlib.sha256(canonical(hashes)).hexdigest()


def actor_alias(policy, depth):
    """Encode the immutable weight revision and serving depth in the actor's public model ID."""
    if type(depth) is not int or depth not in (1, 2, 3):
        raise ValueError("Expected a student depth of one, two or three")
    return f"{policy}-p{depth}"


@dataclass(slots=True)
class ReplayTurn:
    domain: str
    group: str
    index: int
    loop_num_passes: int
    advantage: float
    prompt_token_ids: array
    token_ids: array
    token_logprobs: array
    top_k: int
    top_p: float
    temperature: float


def _check_sampler(top_k, top_p, temperature, logprobs_mode):
    if type(top_k) is not int or type(top_p) not in (int, float) or not 0 < top_p <= 1 or temperature != 1:
        raise ValueError("Expected the student sampling settings with temperature 1.0")
    if logprobs_mode == "raw_logprobs" and top_k <= 0 and top_p == 1:
        return
    if logprobs_mode != "processed_logprobs":
        raise ValueError("Truncated sampling requires the vLLM processed_logprobs serving mode")


def capture_student_turn(response, *, logprobs_mode, top_k, top_p, temperature=1.0):
    """Extract one student's native vLLM chat response before the SDK discards token metadata."""
    _check_sampler(top_k, top_p, temperature, logprobs_mode)
    if len(response["choices"]) != 1:
        raise ValueError("Expected one response per student call")
    choice = response["choices"][0]
    if choice["message"]["role"] != "assistant":
        raise ValueError("Expected a student assistant response")
    prompt, ids = response["prompt_token_ids"], choice["token_ids"]
    entries = choice["logprobs"]["content"]
    usage = response["usage"]
    if len(prompt) != usage["prompt_tokens"] or len(ids) != usage["completion_tokens"] or len(entries) != len(ids):
        raise ValueError("Engine usage disagrees with captured token counts")
    if any(entry["token"] != f"token_id:{token}" for entry, token in zip(entries, ids, strict=True)):
        raise ValueError("Returned log probabilities do not match sampled token IDs")
    return {
        "served_model": response["model"],
        "prompt_token_ids": prompt,
        "token_ids": ids,
        "token_logprobs": [e["logprob"] for e in entries],
        "logprobs_mode": logprobs_mode,
        "temperature": temperature,
        "top_k": top_k,
        "top_p": top_p,
    }


def replay_digest(evidence):
    return digest(canonical([evidence.get("assistant_output_tokens"), evidence["student_turns"]]))


def replay_rows(manifest, graded, receipts, *, require_full_sampling=False, token_opd=False):
    """Join immutable routing and grading identities before an update consumes exact per-call prefixes."""
    if manifest["phase"] != "rollout" or manifest["routing"]["version"] != VERSION or graded["phase"] != "graded":
        raise ValueError("Expected a completed preassigned-depth rollout round")
    identity = ("release", "policy", "step")
    if any(manifest[k] != graded[k] for k in identity):
        raise ValueError("Grade belongs to another policy round")
    expected = {}
    for g in manifest["groups"]:
        verify_group(manifest, g)
        if g["group"] in expected:
            raise ValueError("Duplicate routed group")
        expected[g["group"]] = g

    accepted = {}
    ungraded_receipts = set()
    missing_receipts = set()
    pending = expected.copy()
    for grading in graded["groups"]:
        key = grading["group"]
        group = pending.pop(key, None)
        if not group or any(group[k] != grading[k] for k in ("id", "domain", "difficulty", "loop_num_passes")):
            raise ValueError("Grade does not match a routed group")
        outcomes = grading["outcomes"]
        if len(outcomes) != len(group["rollouts"]):
            raise ValueError("Grade must contain every sampled outcome")
        status = grading["status"]
        if status not in ("update", "invalid_group", "uniform_reward", "zero_advantage"):
            raise ValueError("Unknown group status")
        if not token_opd and status != "update":
            continue
        # Older saved grades may have admitted a group with fewer usable rewards.
        if not token_opd and sum("error" not in outcome for outcome in outcomes) < MIN_GRADED_ROLLOUTS:
            continue
        scored = {}
        for draw, outcome in zip(group["rollouts"], outcomes, strict=True):
            key_index = (key, draw["index"])
            if "error" not in outcome:
                scored[key_index] = outcome
            elif outcome["error"] == MISSING_RECEIPT:
                missing_receipts.add(key_index)
            else:
                ungraded_receipts.add(key_index)
        if not token_opd:
            if len({o["raw"] for o in scored.values()}) < 2 or len({o["reward"] for o in scored.values()}) < 2:
                raise ValueError("Admitted group has no verifier-supported advantage")
            mean = sum(o["reward"] for o in scored.values()) / len(scored)
            for outcome in scored.values():
                advantage = outcome["advantage"]
                if not math.isfinite(advantage) or advantage != outcome["reward"] - mean:
                    raise ValueError("Invalid centered advantage")
        accepted.update(scored)
    if pending:
        raise ValueError("Missing graded groups")

    result = []
    seen = set()
    for receipt in receipts:
        key, index = receipt["group"], receipt["index"]
        if key not in expected or type(index) is not int or not 0 <= index < len(expected[key]["rollouts"]):
            raise ValueError("Unknown receipt group or index")
        if (key, index) in seen:
            raise ValueError("Duplicate rollout receipt")
        seen.add((key, index))
        group = expected[key]
        if (
            any(receipt[k] != manifest[k] for k in identity)
            or type(receipt["loop_num_passes"]) is not int
            or any(receipt[k] != group[k] for k in ("id", "loop_num_passes"))
            or receipt["seed"] != group["rollouts"][index]["seed"]
        ):
            raise ValueError("Receipt does not match its routed policy, task, depth or seed")
        if (key, index) in missing_receipts:
            raise ValueError("Receipt was recorded as missing during grading")
        if (key, index) not in accepted:
            continue
        outcome = accepted.pop((key, index))
        evidence = receipt["evidence"]
        turns = evidence.get("student_turns")
        if not isinstance(turns, list) or not turns or replay_digest(evidence) != outcome.get("replay_sha256"):
            raise ValueError("Student calls are missing or differ from the graded receipt")
        counts = evidence["assistant_output_tokens"]
        if len(counts) != len(turns):
            raise ValueError("Sampled turn count differs from the graded assistant call count")
        served_model = actor_alias(manifest["policy"], group["loop_num_passes"])
        for turn, count in zip(turns, counts, strict=True):
            if turn.get("served_model") != served_model:
                raise ValueError("Student response came from a different served checkpoint or depth")
            prompt, ids, logps = turn["prompt_token_ids"], turn["token_ids"], turn["token_logprobs"]
            _check_sampler(turn["top_k"], turn["top_p"], turn["temperature"], turn["logprobs_mode"])
            if (require_full_sampling or token_opd) and (turn["top_k"] not in (-1, 0) or turn["top_p"] != 1.0):
                raise ValueError("This recipe requires full-vocabulary student sampling")
            if not prompt or any(type(i) is not int or i < 0 for tokens in (prompt, ids) for i in tokens):
                raise ValueError("Missing prompt or invalid sampled token IDs")
            if (
                len(ids) != count
                or len(logps) != count
                or any(type(lp) not in (int, float) or not math.isfinite(lp) or lp > 0 for lp in logps)
            ):
                raise ValueError("Invalid sampled token count or log probabilities")
            if count:
                result.append(
                    ReplayTurn(
                        group["domain"],
                        key,
                        index,
                        group["loop_num_passes"],
                        0.0 if token_opd else outcome["advantage"],
                        array("I", prompt),
                        array("I", ids),
                        array("f", logps),
                        turn["top_k"],
                        turn["top_p"],
                        turn["temperature"],
                    )
                )
    if accepted or not ungraded_receipts <= seen:
        raise ValueError("Missing receipts for admitted groups")
    return result
