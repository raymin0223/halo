"""Select generated Gemma tokens by original assistant turn. No image encoding during mask preparation."""

import json
from bisect import bisect_left, bisect_right
from hashlib import sha256
from itertools import accumulate

import torch

from halo.data.vlm_render import render_vlm_text, render_vlm_training_text, vlm_row_template_kwargs

MAX_RESPONSE_TOKENS = 32_768
# Only the diagnostic render uses these delimiters. They must disappear before tokenization.
START = "⟦HALO_SFT_GENERATION_START⟧"
END = "⟦HALO_SFT_TURN_END⟧"


def _annotated_spans(annotated, plain, assistant_count):
    """Map source assistant indices to character offsets in the original, unmodified tokenization."""
    pieces = annotated.split(START)
    if len(pieces) != assistant_count + 1 or END in pieces[0]:
        raise ValueError("Assistant boundary markers collide with data or the rendered turn count differs.")
    clean = [pieces[0]]
    spans = []
    pos = len(pieces[0])
    for piece in pieces[1:]:
        if piece.count(END) != 1:
            raise ValueError("Ambiguous assistant end marker in annotated training row.")
        body, following = piece.split(END)
        spans.append((pos, pos + len(body)))
        clean.extend((body, following))
        pos += len(body) + len(following)
    if "".join(clean) != plain:
        raise ValueError("Adding diagnostic assistant markers changed the native training render.")
    return spans


def _digest(ids):
    return sha256(ids.numpy().astype("<i4", copy=False).tobytes()).hexdigest()


def _selection(row, count):
    selected = row.get("supervised_assistant_turns")
    if selected is None:
        return list(range(count))
    if (
        not isinstance(selected, list)
        or not selected
        or any(type(i) is not int or not 0 <= i < count for i in selected)
    ):
        raise ValueError("supervised_assistant_turns must be a nonempty list of zero-based assistant indices.")
    if len(set(selected)) != len(selected):
        raise ValueError("Duplicate index in supervised_assistant_turns.")
    return sorted(selected)


def bake_targets(row, *, native):
    """One CPU pass over rendered text. Image expansion does not change the assistant token signature."""
    history, processor, tokenizer = row["history"], native.processor, native.tokenizer
    assistant = [i for i, m in enumerate(history) if m["role"] == "assistant"]
    selected = _selection(row, len(assistant))
    if not selected:
        raise ValueError("The training row contains no assistant targets.")
    kwargs = vlm_row_template_kwargs(row)
    plain = render_vlm_text(processor, history, **kwargs)
    annotated = render_vlm_text(processor, history, chat_template=processor.annotated_template, **kwargs)
    spans = _annotated_spans(annotated, plain, len(assistant))
    final = render_vlm_training_text(processor, tokenizer, history, native.eos_token_ids, **kwargs)
    if final != plain:
        if not final.startswith(plain) or history[-1]["role"] != "assistant" or spans[-1][1] != len(plain):
            raise ValueError("Unassigned closing token in the native training render.")
        spans[-1] = (spans[-1][0], len(final))

    encoded = tokenizer(final, add_special_tokens=False, return_offsets_mapping=True)
    ids = torch.tensor(encoded["input_ids"], dtype=torch.long)
    labels = native._build_labels(ids[None, :], None)[0]
    scored = labels != -100
    ranks = [0, *accumulate(scored.tolist())]
    ends = [end for _, end in encoded["offset_mapping"]]
    starts = [start for start, _ in encoded["offset_mapping"]]
    tool_stop = tokenizer.convert_tokens_to_ids("<|tool_response>")
    turn_stop = tokenizer.convert_tokens_to_ids("<turn|>")
    stops = [k for k, token in enumerate(encoded["input_ids"]) if token in native.eos_token_ids]

    slices = []
    for ordinal in selected:
        left, right = spans[ordinal]
        first = bisect_right(ends, left)
        past = bisect_left(starts, right)
        stop_idx = bisect_left(stops, first)
        if first >= past or starts[first] != left or stop_idx == len(stops) or (stop := stops[stop_idx]) >= past:
            raise ValueError(f"Assistant turn {ordinal} has no verifiable generated response ending at a native stop.")
        index = assistant[ordinal]
        message = history[index]
        fields = json.loads(message.get("fields_json") or "{}")
        calls = bool(fields.get("tool_calls"))
        expected_stop = tool_stop if calls else turn_stop
        if encoded["input_ids"][stop] != expected_stop:
            raise ValueError(f"Assistant turn {ordinal} stopped before its expected native terminator.")
        observed = bool(fields.get("tool_responses")) or (
            index + 1 < len(history) and history[index + 1]["role"] == "tool"
        )
        if calls and observed:
            content = processor.canonical_assistant({**message, **fields}).get("content")
            visible = (
                content.strip()
                if isinstance(content, str)
                else any(p.get("type") != "text" or p.get("text", "").strip() for p in content or [])
            )
            if visible:
                raise ValueError(
                    f"Assistant turn {ordinal} mixes visible output with an observed tool call; use its terminal target prefix."
                )
        elif final[ends[stop] : right].strip():
            raise ValueError(f"Assistant turn {ordinal} has additional output after its native stop.")
        count = stop + 1 - first
        if count > MAX_RESPONSE_TOKENS or ranks[stop + 1] - ranks[first] != count:
            raise ValueError(
                f"Assistant turn {ordinal} has {count} response tokens (limit {MAX_RESPONSE_TOKENS}) or crosses masked input."
            )
        slices.append([ranks[first], ranks[stop + 1]])
    return {"sft_target_mask": json.dumps([_digest(ids[scored]), slices], separators=(",", ":"))}


class SelectedTargetCollator:
    """Intersect Halo labels with the previously verified generated response spans, checking the actual batch IDs."""

    def __init__(self, native):
        self.native = native

    def __call__(self, examples):
        batch = self.native(examples)
        for example, ids, labels in zip(examples, batch["input_ids"], batch["labels"], strict=True):
            digest, slices = json.loads(example["sft_target_mask"])
            positions = torch.nonzero(labels != -100).flatten()
            if _digest(ids[positions]) != digest:
                raise ValueError("The processor's actual scored token stream differs from the target mask.")
            labels.fill_(-100)
            for first, past in slices:
                indices = positions[first:past]
                labels[indices] = ids[indices]
        return batch
