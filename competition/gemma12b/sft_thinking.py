"""Halo SFT with a training-only renderer for native, mixed Gemma 4 trajectories.

Use this entrypoint in place of scripts/training/sft.py with its usual torchrun arguments.
The trainer saves the original processor. Only the raw VLM length filter and collator use
the renderer below, which is also available to offline length measurement.
"""

import hashlib
import logging
from copy import copy
from functools import partial
from pathlib import Path

from transformers import TrainerCallback
from transformers.processing_utils import ProcessorMixin

from competition.gemma12b.sft_batch_order import FourRankEpochSampler
from competition.gemma12b.sft_targets import END, MAX_RESPONSE_TOKENS, START, SelectedTargetCollator, bake_targets
from halo.data.collators.vlm import VLMDataCollator
from halo.data.completion_spans import resolve_span_bounds
from halo.data.pipeline.coordinated_map import coordinated_map, resolve_map_num_proc
from halo.data.pipeline.vlm_rows import prepare_vlm_dataset
from halo.data.sources.loading import is_presharded_dataset_load_across_ranks
from halo.data.turn_markers import resolve_eos_token_ids

# google/gemma-4-12B-it at 43c9d014b231474fa7212dbb48a762566c2b255d (sources.json).
TEMPLATE_SHA256 = "ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4"
_THOUGHT_FORMATS = (("<|channel>thought\n", "<channel|>"), ("<think>", "</think>"))


def _split_thought(text):
    """Extract a leading source rationale, leaving the visible answer or tool action separate."""
    leading = text.lstrip()
    for opener, closer in _THOUGHT_FORMATS:
        if leading.startswith(opener):
            thought, closed, answer = leading[len(opener) :].partition(closer)
            if not closed:
                raise ValueError("Unclosed leading reasoning block in assistant content.")
            return thought.strip(), answer.lstrip()
    return None, text


def canonical_assistant(message):
    """Merge stored rationale aliases and leading inline reasoning exactly once. Keep native tools and media."""
    if message["role"] != "assistant":
        return message
    reasons = []
    for key in ("reasoning", "reasoning_content", "thinking"):
        value = message.get(key)
        if value is not None:
            if not isinstance(value, str):
                raise ValueError(f"Expected assistant {key} to be a string.")
            if value.strip():
                reasons.append(value.strip())

    def clean(text):
        thought, answer = _split_thought(text)
        if thought:
            reasons.append(thought)
        if (
            "<|channel>" in answer
            or "<channel|>" in answer
            or any(answer.lstrip().startswith(o) for o, _ in _THOUGHT_FORMATS)
        ):
            raise ValueError("Unexpected additional reasoning channel in assistant content.")
        return answer

    out = {k: v for k, v in message.items() if k not in ("reasoning", "reasoning_content", "thinking")}
    content = out.get("content")
    if isinstance(content, str):
        out["content"] = clean(content)
    elif isinstance(content, list):
        out["content"] = [
            {**part, "text": clean(part["text"])} if part.get("type") == "text" else part for part in content
        ]
    if reasons:
        if len(set(reasons)) != 1:
            raise ValueError("Conflicting stored and inline reasoning in an assistant turn.")
        out["reasoning"] = reasons[0]
    return out


class _TrainingProcessor(ProcessorMixin):
    """Delegate vision/tokenization to the loaded Gemma processor; canonicalize messages only on chat render."""

    canonical_assistant = staticmethod(canonical_assistant)

    def __init__(self, processor):
        self.stock_processor = processor
        self.processor = copy(processor)
        template = processor.chat_template
        if (
            template != processor.tokenizer.chat_template
            or hashlib.sha256(template.encode()).hexdigest() != TEMPLATE_SHA256
        ):
            raise ValueError("The Gemma 4 multimodal chat template differs from the version pinned in sources.json.")
        # The inference engine pre-fills the thought header after a tool response. In a source
        # reply without stored reasoning the model generates the empty channel's closer, then the action.
        begin = "{%- set ns.prev_message_type = None -%}"
        thought = template[
            template.index("    {%- set thinking_gate") : template.index(
                "            {%- if message.get('tool_calls')"
            )
        ]
        active = template.replace(
            "set enable_thinking = enable_thinking | default(false)", "set enable_thinking = true"
        ).replace(begin, "{%- set after_tool = ns.prev_message_type == 'tool_response' -%}" + begin)
        generated_start = "{%- if role == 'model' and mark_sft_turns | default(false) -%}" + START + "{%- endif -%}"
        thinking = (
            "{%- if role == 'model' and after_tool -%}{{- '<|channel>thought\\n' -}}{%- endif -%}"
            + generated_start
            + "{%- if role == 'model' and thinking_text -%}"
            "{%- if not after_tool -%}{{- '<|channel>thought\\n' -}}{%- endif -%}"
            "{{- thinking_text + '\\n<channel|>' -}}"
            "{%- elif role == 'model' and after_tool -%}{{- '<channel|>' -}}{%- endif -%}"
        )
        # Terminal-prefix data uses the serving template verbatim for earlier turns.
        # Historical reasoning fields follow the request that would be sent to the model.
        terminal = "messages[-1].get('halo_native_target')"
        history = generated_start + thought
        thinking = (
            "{%- if " + terminal + " and not loop.last -%}" + history + "{%- else -%}" + thinking + "{%- endif -%}"
        )
        active = active.replace(thought, thinking)
        # On the served request the history ends before the marked reply. The stock
        # template closes a tool turn that also included visible assistant text.
        # Preserve that closer even when the next target is present in a training row.
        active = active.replace(
            "{%- set next_nt.role = loop_messages[j]['role'] -%}",
            "{%- set next_nt.terminal = loop_messages[j].get('halo_native_target') -%}"
            "{%- set next_nt.role = loop_messages[j]['role'] -%}",
        ).replace(
            "{%- elif continues_into_next -%}",
            "{%- elif continues_into_next and not (next_nt.terminal and ns_tr_out.flag and has_content) -%}",
        )
        # Native generation can emit a visible preamble before a tool call. The stock
        # history serializer places recorded content after calls and observations.
        mixed = terminal + " and loop.last and message.get('tool_calls')"
        active = active.replace(
            "{%- if message.get('tool_calls') -%}",
            "{%- if " + mixed + " -%}{%- if message.content is string -%}{{- message.content | trim -}}"
            "{%- else -%}{%- for part in message.content or [] -%}{{- part.text | trim -}}{%- endfor -%}"
            "{%- endif -%}{%- endif -%}" + "{%- if message.get('tool_calls') -%}",
            1,
        ).replace("{{- captured_content -}}", "{%- if not (" + mixed + ") -%}{{- captured_content -}}{%- endif -%}")
        before_next = "{#- Track previous non-tool role"
        active = active.replace(
            before_next,
            "{%- if role == 'model' and mark_sft_turns | default(false) -%}" + END + "{%- endif -%}" + before_next,
        )
        code_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        active = "{# training renderer " + code_hash + " #}" + active
        self.processor.chat_template = active
        self.annotated_template = "{%- set mark_sft_turns = true -%}" + active

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "processor"), name)

    def __call__(self, **kwargs):
        return self.processor(**kwargs)

    def apply_chat_template(self, conversation, **kwargs):
        if conversation and isinstance(conversation[0], list):
            messages = [[canonical_assistant(msg) for msg in chat] for chat in conversation]
        else:
            messages = [canonical_assistant(msg) for msg in conversation]
        return self.processor.apply_chat_template(messages, **kwargs)


def training_processor(processor):
    return _TrainingProcessor(processor)


def target_collator(renderer, tokenizer, max_length, model_config, generation_config):
    marker = "<|turn>model\n"
    native = VLMDataCollator(
        renderer,
        tokenizer,
        max_length,
        response_prompt_template=marker,
        train_on_completions_only=True,
        model_config=model_config,
        generation_config=generation_config,
    )
    # An empty post-tool thought channel also ends in a special token. The family template's
    # observation closer is what ends the environment's turn, before that channel starts.
    native.span_bounds = resolve_span_bounds(tokenizer, marker, native.eos_token_ids, template_owner=tokenizer)
    block = native.span_bounds.injected_block
    if block is None or (block.opener, block.closer) != tuple(
        tokenizer.convert_tokens_to_ids(["<|tool_response>", "<tool_response|>"])
    ):
        raise ValueError("Could not verify the pinned Gemma native tool observation boundaries.")
    return native


def prepare_thinking_vlm_data(
    ds,
    metadata,
    args,
    training_config,
    model_config,
    processor,
    tokenizer,
    hf_config,
    generation_config,
    *,
    parallelism,
):
    """Match the native SFT data-preparation call with the original trainer/export processor left in place."""
    if metadata is not None:
        raise ValueError("The Gemma trajectory renderer requires raw conversations and images.")
    renderer = training_processor(processor)
    if (
        training_config.train_sampling_strategy == "sequential"
        and parallelism.data_parallel_size == parallelism.world_size == 4
        and training_config.per_device_train_batch_size == 1
        and training_config.gradient_accumulation_steps == 8
    ):
        if "rendered_length" not in ds["train"].column_names:
            raise ValueError("Four-rank sequential SFT requires training rows measured with rendered_length.")
        if is_presharded_dataset_load_across_ranks(args.dataset, 4):
            raise ValueError("Four-rank sequential batch ordering requires the full training split on each rank.")
        if len(ds["train"]) * training_config.num_train_epochs != 32 * training_config.max_steps:
            raise ValueError("The selected rows, epochs and optimizer step budget disagree.")
    logging.getLogger(__name__).info(
        "Using all-turn Gemma reasoning for raw SFT; export template %s.", TEMPLATE_SHA256
    )
    num_proc = resolve_map_num_proc(training_config.dataset_num_proc)
    sizes = {split: len(data) for split, data in ds.items()}
    ds = prepare_vlm_dataset(
        ds,
        args,
        renderer,
        tokenizer,
        training_config.max_length,
        num_proc,
        eos_token_ids=resolve_eos_token_ids(tokenizer, hf_config, generation_config),
        keep=("supervised_assistant_turns", "rendered_length"),
        desc="Processing Gemma trajectory dataset",
    )
    if {split: len(data) for split, data in ds.items()} != sizes:
        raise ValueError(
            "Halo removed over-length rows; remeasure and select the intended training and validation data."
        )
    native = target_collator(renderer, tokenizer, training_config.max_length, hf_config, generation_config)
    ds = coordinated_map(
        ds,
        partial(bake_targets, native=native),
        desc="Checking generated Gemma assistant targets",
        num_proc=num_proc,
        cache_key_extras={
            "training_template": renderer.chat_template,
            "tokenizer": tokenizer,
            "target_policy": hashlib.sha256(Path(__file__).with_name("sft_targets.py").read_bytes()).hexdigest(),
            "terminators": sorted(native.eos_token_ids),
            "span_bounds": repr(native.span_bounds),
            "max_response_tokens": MAX_RESPONSE_TOKENS,
        },
    )
    training_config.remove_unused_columns = False
    gather = (
        hf_config.model_type == "gemma4_unified"
        and training_config.per_device_train_batch_size == training_config.per_device_eval_batch_size == 1
        and parallelism.data_parallel_size == parallelism.world_size
    )
    return ds["train"], ds["test"], None, SelectedTargetCollator(native, project_targets_only=gather)


class CooldownCheckpoints(TrainerCallback):
    """Save weights at epoch boundaries and resumable state at cooldown start and completion."""

    def on_step_end(self, args, state, control, **kwargs):
        boundary = state.max_steps - args.lr_scheduler_kwargs["num_decay_steps"]
        control.should_save = state.global_step % args.save_steps == 0 or state.global_step in (
            boundary,
            state.max_steps,
        )
        args.save_only_model = state.global_step < boundary
        return control


def main():
    from halo.entrypoints.model_setup import load_policy_model  # noqa: PLC0415
    from scripts.training import sft  # noqa: PLC0415

    def load_policy(context, training_config, model_config, args, *, vlm_run, **kwargs):
        if not vlm_run or not args.train_on_completions_only or args.assistant_message_template != "<|turn>model\n":
            raise ValueError(
                "Gemma trajectory SFT requires a raw VLM run and completion masking with the model marker."
            )
        sft._prepare_vlm_data = partial(prepare_thinking_vlm_data, parallelism=context.parallelism_config)
        return load_policy_model(context, training_config, model_config, args, vlm_run=vlm_run, **kwargs)

    # Only this competition entrypoint selects the renderer. Retain Halo's full setup, training and teardown.
    original_data = sft._prepare_vlm_data
    original_run = sft.run_trainer

    def run_with_checkpoints(trainer, context, **kwargs):
        args = trainer.args
        layout = context.parallelism_config
        if (
            args.train_sampling_strategy == "sequential"
            and layout.data_parallel_size == layout.world_size == 4
            and args.per_device_train_batch_size == 1
            and args.gradient_accumulation_steps == 8
        ):
            seed = args.data_seed if args.data_seed is not None else args.seed
            sampler = FourRankEpochSampler(trainer.train_dataset["rendered_length"], seed, args.max_length)
            trainer._get_train_sampler = lambda train_dataset=None: sampler
        if trainer.args.lr_scheduler_type == "warmup_stable_decay" and trainer.args.save_strategy == "steps":
            trainer.add_callback(CooldownCheckpoints())
        return original_run(trainer, context, **kwargs)

    sft.run_trainer = run_with_checkpoints
    sft.load_policy_model = load_policy
    try:
        sft.with_distributed_teardown(sft.main)()
    finally:
        sft.load_policy_model, sft._prepare_vlm_data, sft.run_trainer = load_policy_model, original_data, original_run


if __name__ == "__main__":
    main()
