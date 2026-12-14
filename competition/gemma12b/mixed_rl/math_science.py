"""Single-response Math and Science rollouts and their screened answer rules."""

import re
import unicodedata
from decimal import Decimal
from pathlib import Path

import httpx

from competition.gemma12b.answer_scoring import correct_integer_answer, normalized_answer
from competition.gemma12b.mixed_rl.tool_rollout import student_chat

NUMBER = r"[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,3})?"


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
    if metadata.get("reward_mode") == "exact_integer":
        return int(correct_integer_answer(answer, gold, finish_reason=finish_reason))
    verifier = metadata["verifier"]
    parsed = science_prediction(answer, verifier, answers)
    if parsed is None:
        last = answer.strip().splitlines()[-1].strip()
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
