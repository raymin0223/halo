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


def _annotated_spans(annotated, final, assistant_count, closers):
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
    plain = "".join(clean)
    if final != plain:
        # Halo may append a missing final stop after rendering an assistant message.
        if not spans or spans[-1][1] != len(plain) or not any(final == plain + stop for stop in closers):
            raise ValueError("Adding diagnostic assistant markers changed the native training render.")
        spans[-1] = (spans[-1][0], len(final))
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


def native_terminal_mask(row, native):
    """Match the exact served input IDs and mask all but the generated terminal reply."""
    history = row["history"]
    fields = json.loads(history[-1]["fields_json"])
    ordinal = sum(m["role"] == "assistant" for m in history) - 1
    if row["supervised_assistant_turns"] != [ordinal] or not fields.get("reasoning", "").strip():
        raise ValueError("A native terminal row needs a single rationale-bearing terminal target")
    kwargs = vlm_row_template_kwargs(row)
    processor, tok = native.processor, native.tokenizer
    prompt = render_vlm_text(
        processor.stock_processor, history[:-1], add_generation_prompt=True, enable_thinking=True, **kwargs
    )
    full = render_vlm_text(processor, history, **kwargs)
    header = "<|channel>thought\n"
    rationale = fields["reasoning"] + "\n<channel|>"
    expected = rationale if prompt.endswith(header) else header + rationale
    if not full.startswith(prompt + expected):
        raise ValueError("Served input and rendered target disagree at the thought boundary")
    prompt_ids, all_ids = tok([prompt, full], add_special_tokens=False)["input_ids"]
    stop = tok.convert_tokens_to_ids("<|tool_response>" if fields.get("tool_calls") else "<turn|>")
    left = len(prompt_ids)
    if all_ids[:left] != prompt_ids:
        raise ValueError("Tokenizer changed the served input at the response boundary")
    right = next((i + 1 for i in range(left, len(all_ids)) if all_ids[i] in native.eos_token_ids), None)
    if right is None or all_ids[right - 1] != stop or tok.decode(all_ids[right:]).strip():
        raise ValueError("Invalid native response terminator")
    response = all_ids[left:right]
    opening, closing = tok.convert_tokens_to_ids(["<|channel>", "<channel|>"])
    if response.count(opening) != int(not prompt.endswith(header)) or response.count(closing) != 1:
        raise ValueError("The target contains nested or unmatched thought delimiters")
    if right - left > MAX_RESPONSE_TOKENS:
        raise ValueError("Native response exceeds 32768 generated tokens")
    mask = {
        "terminal": ordinal,
        "generated": len(response),
        "trailing": len(all_ids) - right,
        "digest": _digest(torch.tensor(response, dtype=torch.long)),
    }
    return {"sft_target_mask": json.dumps(mask, separators=(",", ":"))}, len(all_ids), len(response)


def bake_targets(row, *, native):
    """One CPU pass over rendered text. Image expansion does not change the assistant token signature."""
    history, processor, tokenizer = row["history"], native.processor, native.tokenizer
    if history and json.loads(history[-1].get("fields_json") or "{}").get("halo_native_target"):
        return native_terminal_mask(row, native)[0]
    assistant = [i for i, m in enumerate(history) if m["role"] == "assistant"]
    selected = _selection(row, len(assistant))
    if not selected:
        raise ValueError("The training row contains no assistant targets.")
    kwargs = vlm_row_template_kwargs(row)
    annotated = render_vlm_text(processor, history, chat_template=processor.annotated_template, **kwargs)
    final = render_vlm_training_text(processor, tokenizer, history, native.eos_token_ids, **kwargs)
    closers = (
        tokenizer.convert_ids_to_tokens(sorted(native.eos_token_ids)) if history[-1]["role"] == "assistant" else []
    )
    spans = _annotated_spans(annotated, final, len(assistant), closers)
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
            if not final.startswith("response:", ends[stop]):
                raise ValueError(f"Assistant turn {ordinal} contains a tool stop before the actual observation.")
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
    return {"sft_target_mask": json.dumps([_digest(ids[scored]), selected, slices], separators=(",", ":"))}


class SelectedTargetCollator:
    """Intersect Halo labels with the previously verified generated response spans, checking the actual batch IDs."""

    def __init__(self, native, *, project_targets_only=False):
        self.native = native
        self.project_targets_only = project_targets_only

    def __call__(self, examples):
        batch = self.native(examples)
        for example, ids, labels, attention in zip(
            examples, batch["input_ids"], batch["labels"], batch["attention_mask"], strict=True
        ):
            mask = json.loads(example["sft_target_mask"])
            assistant_count = sum(message["role"] == "assistant" for message in example["history"])
            if isinstance(mask, dict):
                # A served post-tool continuation can follow a closed previous turn
                # without a fresh model-role marker. Its exact generated suffix was
                # identified against the stock serving prefix before image expansion.
                if [mask["terminal"]] != _selection(example, assistant_count) or mask[
                    "terminal"
                ] != assistant_count - 1:
                    raise ValueError("Stored terminal index differs from the selected assistant")
                positions = attention.nonzero().flatten()
                right = len(positions) - mask["trailing"]
                left = right - mask["generated"]
                if not (0 < left < right <= len(positions) and right - left <= MAX_RESPONSE_TOKENS):
                    raise ValueError("Terminal response lies outside the attended input or output budget")
                indices = positions[left:right]
                if _digest(ids[indices]) != mask["digest"]:
                    raise ValueError("The actual generated suffix differs from the measured terminal response")
                labels.fill_(-100)
                labels[indices] = ids[indices]
                continue
            digest, selected, slices = mask
            if selected != _selection(example, assistant_count) or len(slices) != len(selected):
                raise ValueError("The selected assistant turns differ from the prepared target mask.")
            positions = torch.nonzero(labels != -100).flatten()
            if _digest(ids[positions]) != digest:
                raise ValueError("The processor's actual scored token stream differs from the target mask.")
            labels.fill_(-100)
            previous_end = 0
            for first, past in slices:
                if not 0 <= previous_end <= first < past <= len(positions) or past - first > MAX_RESPONSE_TOKENS:
                    raise ValueError("The prepared response slice is outside its native generated-token budget.")
                previous_end = past
                indices = positions[first:past]
                labels[indices] = ids[indices]
        if self.project_targets_only:
            if len(examples) != 1:
                raise ValueError("The gathered Gemma output projection requires a single sequence per rank.")
            # Hidden states at j-1 predict the supervised token at j. The final extra
            # position is ignored by the native next-token loss and Halo's shifted metrics.
            labels = batch["labels"][0]
            targets = torch.nonzero(labels[1:] != -100).flatten() + 1
            if not targets.numel() or labels[0] != -100:
                raise ValueError("Expected generated targets preceded by a prompt.")
            batch["logits_to_keep"] = torch.cat((targets - 1, targets.new_tensor([len(labels) - 1])))
            batch["labels"] = torch.cat((labels[:1], labels[targets])).unsqueeze(0)
        return batch
