"""Single-response Math and Science rollouts and their screened answer rules."""

import re
import unicodedata
from decimal import Decimal
from pathlib import Path

import httpx

from competition.gemma12b.mixed_rl.tool_rollout import student_chat

NUMBER = r"[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,3})?"


def normalized_answer(text):
    text = unicodedata.normalize("NFKC", text.strip()).replace("−", "-")
    text = re.sub(r"^(?:final\s+)?answer\s*:\s*", "", text, flags=re.I).strip()
    for start, end in (("\\(", "\\)"), ("$$", "$$"), ("$", "$"), ("**", "**"), ("`", "`")):
        if text.startswith(start) and text.endswith(end) and len(text) > len(start) + len(end):
            text = text[len(start) : -len(end)].strip()
    boxed = re.fullmatch(r"\\(?:boxed|fbox)\{(.*)\}", text)
    if boxed:
        text = boxed[1].strip()
    text = re.sub(r"\\(?:mathrm|text)\{([^{}]+)\}", r"\1", text)
    text = re.sub(r"\s*(?:×|\\times)\s*10\s*\^\s*\{?([+-]?[0-9]{1,3})\}?", r"e\1", text)
    return text.strip().removesuffix(".").strip()


def integer_answer(last):
    last = re.sub(r"\\(?:,|!|;|quad\b|qquad\b)", "", last).replace("{,}", ",")
    boxed = re.search(
        r"\\(?:boxed|fbox)\s*\{\s*(?:\\(?:text|mathrm)\{)?\s*([+-]?[\d,]+)\s*\}?\s*\}\s*[\s$.\\)\]]*$",
        last,
    )
    raw = boxed[1] if boxed else normalized_answer(last)
    if not re.fullmatch(r"[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)", raw):
        return None
    try:
        return int(raw.replace(",", ""))
    except ValueError:
        return None


def science_prediction(text, verifier, answers):
    value = normalized_answer(text)
    if verifier == "choice_letter":
        letter = re.fullmatch(r"\(?([A-Ja-j])\)?", value)
        if letter and ord(letter[1].upper()) - ord("A") < len(answers["choices"]):
            return letter[1].upper()
        return None
    if verifier != "exact_decimal":
        raise ValueError(f"Unknown Science answer verifier: {verifier}")
    match = re.fullmatch(rf"({NUMBER})(?:\s*(.*?))?", value)
    if not match:
        return None
    suffix = "".join((match[2] or "").split())
    unit = "".join(unicodedata.normalize("NFKC", answers.get("unit") or "").split())
    if suffix and suffix != unit:
        return None
    return match[1].replace(",", "")


def score(task, answer, finish_reason):
    """Return the binary score from the stock E4B screening protocol."""
    if finish_reason != "stop" or not answer.strip():
        return 0
    metadata = task["metadata"]
    answers = task["private"]
    gold = answers["gold_answer"]
    last = answer.strip().splitlines()[-1].strip()
    if metadata.get("reward_mode") == "exact_integer":
        return int(integer_answer(last) == int(gold))
    verifier = metadata["verifier"]
    parsed = science_prediction(answer, verifier, answers)
    if parsed is None:
        last = re.sub(r"^(?:the )?final (?:answer|number) is\s+", "", last, flags=re.I)
        parsed = science_prediction(last, verifier, answers)
    if parsed is None:
        return 0
    if verifier == "choice_letter":
        return int(parsed == gold)
    expected = Decimal(gold)
    return int(abs(Decimal(parsed) - expected) <= abs(expected) / 100)


def run_math_science(row, student, seed, episode_dir):
    """Sample one user-only turn with the online policy and retain its replay evidence."""
    messages = [{"role": "user", "content": row["prompt"]}]
    with httpx.Client(timeout=3600, trust_env=False) as client:
        reply = student_chat(client, student, messages, [], seed)
    if reply is None:
        raise ValueError("Initial Math or Science prompt exceeds the serving context")
    message, finish, native = reply
    return {
        "episode_dir": str(Path(episode_dir).resolve()),
        "final_answer": message.get("content", "").strip(),
        "finish_reason": finish,
        "assistant_output_tokens": [len(native["token_ids"])],
        "student_turns": [native],
    }
