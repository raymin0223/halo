"""Identify a completed frozen-customer call whose length limit leaves τ² without a message."""

import json

from competition.gemma12b.agents.support import MAX_TOKENS

REASON = "support_customer_length_limit"


class CustomerLengthLimit(ValueError):
    def __init__(self, proof):
        self.proof = proof
        super().__init__(f"Frozen customer {proof['model']} hit its generation limit without text or tool calls")


def check_customer_message(message, model):
    if (
        (message.raw_data or {}).get("finish_reason") != "length"
        or message.has_text_content()
        or message.is_tool_call()
    ):
        return
    raise CustomerLengthLimit(
        {
            "model": model,
            "finish_reason": "length",
            "max_tokens": MAX_TOKENS,
            "has_text": False,
            "has_tool_calls": False,
            **{k: v for k, v in (message.usage or {}).items() if k in ("prompt_tokens", "completion_tokens")},
        }
    )


def saved_limit(folder, manifest, group, draw):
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
    expected = {
        "model": "gemma-base",
        "finish_reason": "length",
        "max_tokens": MAX_TOKENS,
        "has_text": False,
        "has_tool_calls": False,
    }
    proof = record.get("customer_limit", {})
    if all(record.get(k) == v for k, v in identity.items()) and all(proof.get(k) == v for k, v in expected.items()):
        return proof
    return None
