"""Evaluation scoring and the integer answer rule shared with training."""

import re
import unicodedata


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


def correct_integer_answer(answer, reference, *, finish_reason):
    if finish_reason != "stop" or not answer.strip():
        return False
    return integer_answer(answer.strip().splitlines()[-1].strip()) == int(reference)


def final_text(decoded):
    if "<|channel>thought" in decoded and "<channel|>" not in decoded:
        return ""
    return re.split(r"<turn\|>|<eos>", decoded.rsplit("<channel|>", 1)[-1], maxsplit=1)[0].strip()


def mmlu_pro_answer(output):
    final = final_text(output)
    # Prefer the requested standalone answer over letters in the explanation.
    if final:
        match = re.fullmatch(r"Answer:[ \t]*([A-J])\.?", final.splitlines()[-1].strip())
        if match:
            return match[1]
    for pattern in (r"(?i:\banswer is)\s*\(?([A-J])\b", r"(?i:\banswer:)\s*\(?([A-J])\b"):
        match = re.search(pattern, final)
        if match:
            return match.group(1)
    letters = re.findall(r"\b[A-J]\b", final)
    return letters[-1] if letters else None


def correct(source, output, reference, mmlu_pro_extraction=False, *, finish_reason="stop"):
    if source == "aime":
        return correct_integer_answer(final_text(output), reference, finish_reason=finish_reason)
    if source == "mmlu" and mmlu_pro_extraction:
        return mmlu_pro_answer(output) == reference
    final = final_text(output).splitlines()
    if not final:
        return False
    answer = re.sub(r"^Answer:\s*", "", final[-1].strip(), flags=re.I).strip()
    if source == "mmlu":
        return bool(re.fullmatch(r"[A-J]", answer.upper()) and answer.upper() == reference)
    match = re.fullmatch(r"\(\s*(\d{1,4})\s*,\s*(\d{1,4})\s*\)", answer)
    if not match:
        return False
    x, y = map(int, match.groups())
    left, top, right, bottom = reference
    return left <= x <= right and top <= y <= bottom
