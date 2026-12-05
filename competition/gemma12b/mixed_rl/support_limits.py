"""Identify and preserve generation-limit failures from the frozen τ² customer."""

import json

from competition.gemma12b.agents.support import MAX_TOKENS

REASON = "support_customer_length_limit"
E4B_CUSTOMER_MAX_TOKENS = 4096


class CustomerLengthLimit(ValueError):
    def __init__(self, proof):
        self.proof = proof
        super().__init__(f"Frozen customer {proof['model']} hit its {proof['max_tokens']}-token generation limit")


def _matches_limit(proof, customer_max_tokens):
    limit = MAX_TOKENS if customer_max_tokens is None else customer_max_tokens
    has_text = proof.get("has_text")
    has_tool_calls = proof.get("has_tool_calls")
    if proof.get("max_tokens") != limit or type(has_text) is not bool or type(has_tool_calls) is not bool:
        return False
    reason = proof.get("finish_reason")
    if customer_max_tokens is None:
        return reason == "length" and not has_text and not has_tool_calls
    # vLLM may report tool_calls instead of length after parsing a tool call at the limit.
    return reason == "length" or (
        reason == "tool_calls" and has_tool_calls and proof.get("completion_tokens") == limit
    )


def check_customer_message(message, model, *, customer_max_tokens=None):
    proof = {
        "model": model,
        "finish_reason": (message.raw_data or {}).get("finish_reason"),
        "max_tokens": MAX_TOKENS if customer_max_tokens is None else customer_max_tokens,
        "has_text": message.has_text_content(),
        "has_tool_calls": message.is_tool_call(),
        **{k: v for k, v in (message.usage or {}).items() if k in ("prompt_tokens", "completion_tokens")},
    }
    if _matches_limit(proof, customer_max_tokens):
        raise CustomerLengthLimit(proof)


def saved_limit(folder, manifest, group, draw, *, customer_max_tokens=None):
    if group["domain"] != "support":
        return None
    path = folder / "episode-errors" / group["group"] / f"{draw['index']}.json"
    if not path.is_file():
        return None
    record = json.loads(path.read_bytes())
    if record.get("inconclusive_reason") != REASON:
        return None
    identity = {k: manifest[k] for k in ("policy", "release", "step")}
    identity.update({k: group[k] for k in ("group", "id", "loop_num_passes")}, **draw)
    proof = record.get("customer_limit", {})
    if (
        all(record.get(k) == v for k, v in identity.items())
        and proof.get("model") == "gemma-base"
        and _matches_limit(proof, customer_max_tokens)
    ):
        return proof
    return None
