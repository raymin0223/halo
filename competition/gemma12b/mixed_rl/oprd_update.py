"""Apply one verifier-driven OPRD update to the frozen round's Inkling student."""

# ruff: noqa: T201

import argparse
import json
import math
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic

import torch

from competition.gemma12b.mixed_rl.oprd_checkpoints import modeling_file
from competition.gemma12b.mixed_rl.oprd_offload import can_keep_long_replay_on_gpu, offload_replay_checkpoints
from competition.gemma12b.mixed_rl.oprd_prefix import can_reuse_prefixes, replay_prefixes
from competition.gemma12b.mixed_rl.oprd_prefix_cache import FrozenPrefixReplay, frozen_prefix_lengths
from competition.gemma12b.mixed_rl.oprd_replay import policy_revision, replay_rows
from competition.gemma12b.mixed_rl.oprd_scoring import (
    active_hidden,
    guide_student_logits,
    load_gemma,
    prepare_student,
    project_logits,
    verify_vocabularies,
)
from competition.gemma12b.mixed_rl.pool import canonical, lines
from competition.gemma12b.mixed_rl.routing import FIXED_DEPTH_ROUTING, fixed_depth
from competition.gemma12b.native_e4b import is_stock_e4b, preserve_stock_e4b_shared_kv
from halo.kernels.logprobs import selective_logprobs
from halo.optimizers.adamw_bf16 import AdamWBF16


def sampled_logps(logits, actions, top_k, top_p):
    """Score the same temperature-one categorical policy as the rollout, including top-k/nucleus truncation."""
    width = logits.size(-1)
    k = min(top_k, width) if top_k > 0 else width
    if k == width and top_p == 1:
        return selective_logprobs(logits[None], actions[None])[0]
    # The common top-64 path sorts only 64 values. Include ties at the kth
    # threshold as vLLM does. Fall back to the full sort only for unusually large tied sets.
    probe = logits.detach().topk(min(2 * k, width), sorted=True) if k < width else None
    compact = probe is not None and not (probe.values[:, k - 1] == probe.values[:, -1]).any().item()
    if compact:
        ids = probe.indices.flip(-1)
        values = logits.gather(-1, ids).float()
        values = values.masked_fill(values < probe.values[:, k - 1, None], -torch.inf)
    else:
        ids = logits.detach().argsort(dim=-1)
        values = logits.gather(-1, ids).float()
        if k < width:
            cutoff = values[:, width - k].unsqueeze(-1)
            values = values.masked_fill(values < cutoff, -torch.inf)
    if top_p < 1:
        # In tied nucleus boundaries different sorting kernels may keep different IDs.
        outside = values.detach().softmax(-1).cumsum(-1) <= 1 - top_p
        outside[:, -1] = False
        if compact:
            # At a tied nucleus boundary, topk may order equal IDs differently
            # from vLLM's full ascending sort. Resolve only the affected rows.
            ties = ((outside[:, :-1] != outside[:, 1:]) & (values[:, :-1] == values[:, 1:])).any(-1)
            if ties.any().item():
                ids = ids.clone()
                ids[ties] = logits.detach()[ties].argsort(dim=-1)[:, -ids.size(1) :]
                values = logits.gather(-1, ids).float().masked_fill(values.detach().isneginf(), -torch.inf)
        values = values.masked_fill(outside, -torch.inf)
    target = torch.where(ids == actions[:, None], values, -torch.inf).amax(-1)
    return target - values.logsumexp(-1)


GPU_CHECKPOINT_TOKENS = 32_768


def _call_shape(row):
    actions = len(row.token_ids)
    return len(row.prompt_token_ids) + actions - 1, row.loop_num_passes, actions


def _replay_cost(length, depth, actions):
    # Global attention grows quadratically with context, and sampled actions also use the output head.
    weight = length * (1 + depth) * (1 + length / GPU_CHECKPOINT_TOKENS) + 2 * actions
    if length > GPU_CHECKPOINT_TOKENS:
        weight += 0.5 * length * (depth - 1)
    return weight


def partition_replay(rows, workers, *, distribute_offloaded=False, profile=None):
    """Assign work deterministically and prefer replicas without Adam state for long contexts."""
    if workers == 1:
        return [rows]
    assignment = [0] * len(rows)
    loads = [0.0] * workers
    scheduled = []
    orders = []
    for i, row in enumerate(rows):
        if profile is None:
            length, depth, actions = _call_shape(row)
            weight = _replay_cost(length, depth, actions)
        else:
            length, depth, weight = profile(row)
        scheduled.append((length > GPU_CHECKPOINT_TOKENS, weight, i))
        orders.append((length + 1) * (1 + depth))

    offload_workers = range(1, workers) if distribute_offloaded else (workers - 1,)
    # Allocate long calls first so they count against the assigned replica's remaining capacity.
    for offload, weight, i in sorted(scheduled, key=lambda item: item[:2], reverse=True):
        candidates = offload_workers if offload else range(workers)
        worker = min(candidates, key=loads.__getitem__)
        assignment[i] = worker
        loads[worker] += weight

    partitions = [[] for _ in range(workers)]
    for i in sorted(range(len(rows)), key=orders.__getitem__, reverse=True):
        partitions[assignment[i]].append(rows[i])
    return partitions


def merge_replay_gradients(student, replica):
    """Move one completed shard into the optimizer's existing gradient buffers."""
    for (name, target), (source_name, source) in zip(
        student.named_parameters(), replica.named_parameters(), strict=True
    ):
        if name != source_name or target.shape != source.shape:
            raise ValueError("Student replicas disagree on parameter names or shapes")
        if source.grad is not None:
            incoming = source.grad.detach().to(target.device)
            if target.grad is None:
                target.grad = incoming
            else:
                target.grad.add_(incoming)
            source.grad = None


def _turn_positions(row):
    start = len(row.prompt_token_ids) - 1
    return torch.arange(start, start + len(row.token_ids))


def _turn_input(row):
    return {"input_ids": torch.tensor([row.prompt_token_ids + row.token_ids[:-1]], dtype=torch.long)}


@dataclass(frozen=True)
class ReplaySettings:
    total: int
    strength: float
    negative_scale: float
    chunk_tokens: int
    support_top_k: int
    guidance_direction: str
    merge_student: bool
    merge_frozen: bool
    cache_frozen: bool


@dataclass(slots=True)
class ReplayMemory:
    adaptive: bool = False
    resident: int = 0
    offloaded: int = 0
    forward_ooms: int = 0
    shard_ooms: int = 0


class _ResidentReplayOOM(torch.cuda.OutOfMemoryError):
    """A resident call ran out of memory after its forward and may have changed gradients."""


def _student_hidden(student, inputs, positions, depth, chunk_tokens, memory):
    device = student.get_input_embeddings().weight.device
    length = inputs["input_ids"].size(1)
    if device.type != "cuda" or length <= GPU_CHECKPOINT_TOKENS:
        return active_hidden(student, inputs, positions, depth=depth), False
    if (
        memory is not None
        and memory.adaptive
        and can_keep_long_replay_on_gpu(student, length, depth, chunk_tokens=chunk_tokens)
    ):
        try:
            hidden = active_hidden(student, inputs, positions, depth=depth)
        except torch.cuda.OutOfMemoryError:
            # No backward has run for this call. Drop the failed graph before freeing cached memory.
            memory.adaptive = False
            memory.forward_ooms += 1
        else:
            memory.resident += 1
            return hidden, True
        torch.cuda.empty_cache()
    if memory is not None:
        memory.offloaded += 1
    with offload_replay_checkpoints():
        return active_hidden(student, inputs, positions, depth=depth), False


def _backward_student(
    student,
    teacher,
    reference,
    turns,
    inputs,
    positions,
    teacher_hidden,
    reference_hidden,
    statistics,
    settings,
    *,
    memory=None,
):
    action_indices = None
    if len(turns) > 1:
        positions, action_indices = positions.unique(return_inverse=True)
        action_indices = action_indices.to(student.get_input_embeddings().weight.device)
    hidden, resident = _student_hidden(
        student, inputs, positions, turns[0].loop_num_passes, settings.chunk_tokens, memory
    )
    try:
        _backward_from_hidden(
            student,
            teacher,
            reference,
            turns,
            hidden,
            action_indices,
            teacher_hidden,
            reference_hidden,
            statistics,
            settings,
        )
    except torch.cuda.OutOfMemoryError as error:
        if resident:
            raise _ResidentReplayOOM(str(error)) from error
        raise


def _backward_from_hidden(
    student, teacher, reference, turns, hidden, action_indices, teacher_hidden, reference_hidden, statistics, settings
):
    device = hidden.device
    # Aggregate repeated predictor gradients in FP32 when several actions use the same hidden state.
    hidden_grad = (
        torch.zeros_like(hidden, dtype=torch.float32) if action_indices is not None else torch.empty_like(hidden)
    )
    offset = 0
    for row in turns:
        actions = torch.tensor(row.token_ids, device=device)
        old = torch.tensor(row.token_logprobs, device=device, dtype=torch.float32)
        for start in range(0, len(actions), settings.chunk_tokens):
            end = min(start + settings.chunk_tokens, len(actions))
            chunk = slice(start, end)
            batch_slice = slice(offset + start, offset + end)
            indices = action_indices[batch_slice] if action_indices is not None else None
            leaf = (
                (hidden[batch_slice] if indices is None else hidden.index_select(0, indices)).detach().requires_grad_()
            )
            logits = project_logits(student, leaf).float()
            sampled = actions[chunk]
            if teacher_hidden is not None:
                logits = guide_student_logits(
                    logits,
                    sampled,
                    teacher,
                    teacher_hidden[batch_slice],
                    strength=settings.strength,
                    negative_scale=settings.negative_scale,
                    support_top_k=settings.support_top_k,
                    guidance_direction=settings.guidance_direction,
                    reference=reference,
                    reference_hidden=reference_hidden[batch_slice] if reference_hidden is not None else None,
                )
            new = sampled_logps(logits, sampled, row.top_k, row.top_p)
            ratio = (new - old[chunk]).exp()
            gain = torch.minimum(ratio * row.advantage, ratio.clamp(0.80, 1.28) * row.advantage)
            loss = -gain.sum() / settings.total
            loss.backward()
            with torch.no_grad():
                if indices is None:
                    hidden_grad[batch_slice].copy_(leaf.grad)
                else:
                    hidden_grad.index_add_(0, indices, leaf.grad.float())
                statistics[0] += loss
                statistics[1] += ((ratio < 0.80) | (ratio > 1.28)).sum()
                statistics[2] += torch.isneginf(new).sum()
        offset += len(actions)
    # Each recorded action keeps its own behavior log-probability and verifier advantage.
    hidden.backward(hidden_grad.to(hidden.dtype))


@torch.no_grad()
def _score_frozen(model, replay, prefix, inputs, positions, *, anchor_length, merge, lock):
    with lock:
        if replay is not None:
            return replay(prefix.input_ids, positions, anchor_length)
        if merge or len(prefix.turns) == 1:
            return active_hidden(model, inputs, positions)
        # A model may have context-dependent RoPE or another incompatibility with merged scoring.
        return torch.cat([active_hidden(model, _turn_input(row), _turn_positions(row)) for row in prefix.turns])


def _frozen_jobs(prefixes, *, reuse):
    if not reuse:
        return [(prefix, 0) for prefix in prefixes]
    lengths = frozen_prefix_lengths([prefix.input_ids for prefix in prefixes])
    # Consecutive calls share the one immutable anchor on their worker.
    groups = {}
    for i, (prefix, length) in enumerate(zip(prefixes, lengths, strict=True)):
        key = prefix.input_ids[:length].tobytes() if length else i
        groups.setdefault(key, []).append((prefix, length))
    return list(chain.from_iterable(groups.values()))


def accumulate_rows(student, teacher, reference, prefixes, *, settings, locks, memory):
    device = student.get_input_embeddings().weight.device
    statistics = torch.zeros(3, device=device)
    use_teacher = settings.strength > 0 or settings.negative_scale > 0
    last_report = monotonic()
    call_count = sum(len(p.turns) for p in prefixes)
    action_tokens = completed = 0
    work = _frozen_jobs(prefixes, reuse=settings.cache_frozen and device.type == "cuda")
    use_shared_kv = any(length for _, length in work)
    teacher_replay = FrozenPrefixReplay(teacher) if use_shared_kv else None
    reference_replay = FrozenPrefixReplay(reference) if use_shared_kv and reference is not None else None
    if prefixes:
        print(f"Replay {device}: {call_count} calls, {sum(p.actions for p in prefixes)} sampled tokens", flush=True)
    for index, (prefix, anchor_length) in enumerate(work, start=1):
        turns = prefix.turns
        positions = [_turn_positions(row) for row in turns]
        all_positions = torch.cat(positions) if len(positions) > 1 else positions[0]
        inputs = {"input_ids": torch.tensor([prefix.input_ids], dtype=torch.long)}

        teacher_hidden = reference_hidden = None
        if use_teacher:
            frozen_options = {"anchor_length": anchor_length, "merge": settings.merge_frozen}
            teacher_hidden = _score_frozen(
                teacher, teacher_replay, prefix, inputs, all_positions, lock=locks[0], **frozen_options
            )
            if reference is not None:
                reference_hidden = _score_frozen(
                    reference, reference_replay, prefix, inputs, all_positions, lock=locks[1], **frozen_options
                )

        if settings.merge_student or len(turns) == 1:
            _backward_student(
                student,
                teacher,
                reference,
                turns,
                inputs,
                all_positions,
                teacher_hidden,
                reference_hidden,
                statistics,
                settings,
                memory=memory,
            )
        else:
            offset = 0
            for row, pos in zip(turns, positions, strict=True):
                end = offset + len(row.token_ids)
                _backward_student(
                    student,
                    teacher,
                    reference,
                    (row,),
                    _turn_input(row),
                    pos,
                    teacher_hidden[offset:end] if teacher_hidden is not None else None,
                    reference_hidden[offset:end] if reference_hidden is not None else None,
                    statistics,
                    settings,
                    memory=memory,
                )
                offset = end
        action_tokens += prefix.actions
        completed += len(turns)
        now = monotonic()
        if now - last_report >= 60 or index == len(prefixes):
            print(
                f"Replay {device}: {completed}/{call_count} calls, {action_tokens} sampled tokens processed",
                flush=True,
            )
            last_report = now
    frozen_inputs = (
        sum(len(prefix.input_ids) for prefix in prefixes)
        if settings.merge_frozen
        else sum(_call_shape(row)[0] for prefix in prefixes for row in prefix.turns)
    )
    frozen_forwards = len(prefixes) if settings.merge_frozen else call_count
    replay_counts = Counter(
        long_gpu_resident_calls=memory.resident,
        long_host_offload_calls=memory.offloaded,
        resident_forward_oom_retries=memory.forward_ooms,
        resident_shard_oom_retries=memory.shard_ooms,
    )
    for name, model, replay in (("teacher", teacher, teacher_replay), ("reference", reference, reference_replay)):
        if use_teacher and model is not None:
            replay_counts[f"{name}_forwards"] = replay.forward_calls if replay is not None else frozen_forwards
            replay_counts[f"{name}_input_tokens"] = replay.input_tokens if replay is not None else frozen_inputs
            replay_counts[f"{name}_prefix_cache_hits"] = replay.cache_hits if replay is not None else 0
    return statistics.detach(), replay_counts


def update_round(
    student,
    teacher,
    reference,
    optimizer,
    rows,
    *,
    strength,
    negative_scale,
    chunk_tokens=128,
    support_top_k=10,
    replicas=(),
    guidance_direction="logit-delta",
    prefix_reuse="off",
    replay_offload="adaptive",
):
    """Apply one update. With guidance enabled, a missing reference reuses the student logits."""
    if (
        chunk_tokens < 1
        or support_top_k < 1
        or not all(math.isfinite(x) and x >= 0 for x in (strength, negative_scale))
    ):
        raise ValueError("Invalid OPRD chunk size or branch strength")
    if guidance_direction == "reverse-kl" and reference is not None:
        raise ValueError("Reverse-KL guidance requires the current student as its reference.")
    if replay_offload not in ("adaptive", "host"):
        raise ValueError(f"Unknown replay offload policy: {replay_offload}")
    total = sum(len(r.token_ids) for r in rows)
    active = [row for row in rows if row.advantage]
    if not total or not active:
        return {"updated": False, "tokens": 0}
    guided = strength > 0 or negative_scale > 0
    if guided and teacher is None:
        raise ValueError("Gradient guidance requires a frozen teacher.")
    if prefix_reuse not in ("off", "frozen", "nested", "all"):
        raise ValueError(f"Unknown replay prefix reuse mode: {prefix_reuse}")
    optimizer.zero_grad(set_to_none=True)
    merge_student = prefix_reuse in ("all", "nested") and can_reuse_prefixes(student)
    merge_frozen = (
        guided and prefix_reuse != "off" and all(can_reuse_prefixes(m) for m in (teacher, reference) if m is not None)
    )
    prefixes = replay_prefixes(active, reuse=merge_student or merge_frozen)
    models = (student, *replicas)[: len(prefixes)]

    def replay_profile(prefix):
        length, depth = len(prefix.input_ids), prefix.loop_num_passes
        weight = (
            _replay_cost(length, depth, prefix.actions)
            if merge_student
            else sum(_replay_cost(*_call_shape(row)) for row in prefix.turns)
        )
        return length, depth, weight

    partitions = partition_replay(
        prefixes, len(models), distribute_offloaded=reference is None, profile=replay_profile
    )
    input_tokens = sum(_call_shape(row)[0] for row in active)
    unique_tokens = sum(len(prefix.input_ids) for prefix in prefixes)
    settings = ReplaySettings(
        total,
        strength,
        negative_scale,
        chunk_tokens,
        support_top_k,
        guidance_direction,
        merge_student,
        merge_frozen,
        merge_frozen and prefix_reuse in ("all", "frozen"),
    )
    teacher_lock = Lock()
    locks = (teacher_lock, teacher_lock if teacher is reference else Lock())

    occupied = {
        model.get_input_embeddings().weight.device for model in (student, teacher, reference) if model is not None
    }

    def replay_shard(model, partition, memory):
        return accumulate_rows(model, teacher, reference, partition, settings=settings, locks=locks, memory=memory)

    def worker_step(index):
        model = models[index]
        device = model.get_input_embeddings().weight.device
        partition = partitions[index]
        with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
            if index:
                model.zero_grad(set_to_none=True)
            memory = ReplayMemory(adaptive=bool(index) and device not in occupied and replay_offload == "adaptive")
            try:
                return replay_shard(model, partition, memory)
            except _ResidentReplayOOM:
                pass
            # This replica has not contributed gradients anywhere else. Start its shard over once
            # from the same parameters. Leave the exception scope before releasing the failed graph.
            print(
                f"Replay {device}: resident backward ran out of memory; retrying this shard with host offload",
                flush=True,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            model.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            return replay_shard(model, partition, ReplayMemory(forward_ooms=memory.forward_ooms, shard_ooms=1))

    if len(models) == 1:
        statistics, replay_counts = worker_step(0)
    else:
        with ThreadPoolExecutor(len(models)) as pool:
            (statistics, replay_counts), *rest = pool.map(worker_step, range(len(models)))
        for other, (metrics, counts) in zip(models[1:], rest, strict=True):
            statistics += metrics.to(statistics.device)
            replay_counts.update(counts)
            merge_replay_gradients(student, other)
    norm = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0, error_if_nonfinite=True)
    loss, clipped, unsupported = statistics.tolist()
    if not math.isfinite(loss):
        raise FloatingPointError("Nonfinite GRPO loss")
    optimizer.step()
    return {
        "updated": True,
        "tokens": total,
        "prefix_reuse": prefix_reuse,
        "replay_offload": replay_offload,
        "replay_sampled_calls": len(active),
        "replay_input_tokens": input_tokens,
        "student_forwards": len(prefixes) if merge_student else len(active),
        "student_input_tokens": unique_tokens if merge_student else input_tokens,
        **replay_counts,
        "loss": loss,
        "clip_fraction": clipped / total,
        "outside_sampling_support": int(unsupported),
        "grad_norm": norm.item(),
    }


def load_optimizer(student, lr, weight_decay, saved_state=None):
    named = dict(student.named_parameters())
    optimizer = AdamWBF16(
        [{"params": list(named.values()), "param_names": list(named)}], lr=lr, weight_decay=weight_decay
    )
    if saved_state is not None:
        optimizer.load_state_dict(torch.load(saved_state, mmap=True, weights_only=True, map_location="cpu"))
        for group in optimizer.param_groups:
            group.update(lr=lr, weight_decay=weight_decay)
    return optimizer


def run(args):
    if getattr(args, "verify_replay_only", False) and getattr(args, "shared_replay", "off") != "verify":
        raise ValueError("--verify-replay-only requires --shared-replay verify")
    if getattr(args, "shared_replay", "off") == "off":
        return _run(args)
    from competition.gemma12b.mixed_rl.replay_exchange import exchange  # noqa: PLC0415

    if not (
        args.update_trainer == "halo"
        and args.parallel_students
        and args.full_loop_backprop
        and args.reference_source == "student"
        and args.guidance_direction == "reverse-kl"
        and args.require_full_sampling
        and not args.token_opd
        and args.negative_scale is not None
    ):
        raise ValueError("Shared replay requires the full-backprop v6 Halo agent recipe")
    width = torch.cuda.device_count() - int(bool(args.strength or args.negative_scale))
    if width < 2:
        if getattr(args, "verify_replay_only", False):
            raise RuntimeError("Verification requires at least two student GPUs on the main host")
        return _run(args)
    with exchange(args, json.loads(args.round.read_bytes()), width) as peer:
        if peer is None and getattr(args, "verify_replay_only", False):
            raise RuntimeError("No auxiliary replay worker is ready")
        return _run(args, replay_exchange=peer)


def _run(args, replay_exchange=None):
    if args.command == "revision":
        print(policy_revision(args.student))
        return
    token_opd = getattr(args, "token_opd", False)
    halo_trainer = getattr(args, "update_trainer", "legacy") == "halo"
    if token_opd and (
        not halo_trainer or args.teacher is None or args.reference is not None or args.strength or args.negative_scale
    ):
        raise ValueError("Sampled-token OPD requires Halo, a frozen teacher, and zero OPRD coefficients.")
    parallel_opd_teacher = getattr(args, "parallel_opd_teacher", False)
    if parallel_opd_teacher and not (token_opd and args.parallel_students):
        raise ValueError("Parallel OPD teacher scoring requires sampled-token OPD and parallel student replay.")
    student_reference = args.reference_source == "student"
    if args.guidance_direction == "reverse-kl" and not student_reference:
        raise ValueError("--guidance-direction reverse-kl requires --reference-source student.")
    if student_reference and args.reference is not None:
        raise ValueError("Pass --reference only with --reference-source checkpoint.")
    manifest = json.loads(args.round.read_bytes())
    graded = json.loads(args.graded.read_bytes())
    if policy_revision(args.student) != manifest["policy"]:
        raise ValueError("Student checkpoint differs from the policy that generated the round")
    rows = replay_rows(
        manifest, graded, lines(args.receipts), require_full_sampling=args.require_full_sampling, token_opd=token_opd
    )
    if not rows:
        if getattr(args, "verify_replay_only", False):
            raise RuntimeError("Cannot verify an empty replay")
        print('{"updated": false, "tokens": 0}')
        return
    if args.output.exists() or args.output.resolve().is_relative_to(args.student.resolve()):
        raise ValueError("Choose a new sibling directory for the updated checkpoint")
    if not math.isfinite(args.lr) or args.lr <= 0 or args.warmup < 1:
        raise ValueError("Learning rate and negative-branch warm-up must be positive")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        raise ValueError("Weight decay must be finite and nonnegative")
    if not all(math.isfinite(x) and x >= 0 for x in (args.strength, args.negative_scale or 0)):
        raise ValueError("OPRD branch strengths must be finite and nonnegative")
    guided = bool(args.strength or args.negative_scale)
    stock = is_stock_e4b(json.loads((args.student / "config.json").read_bytes()))
    if stock and (
        args.reference is not None or (guided and (not student_reference or args.guidance_direction != "reverse-kl"))
    ):
        raise ValueError("Stock E4B OPRD requires a detached student reference and reverse-KL guidance")
    if stock and args.teacher is not None and not (guided or token_opd):
        raise ValueError("Stock E4B GRPO does not use a teacher model")
    routing = manifest.get("routing", {})
    if stock and (routing.get("strategy") != FIXED_DEPTH_ROUTING or fixed_depth(routing.get("depth_counts")) != 1):
        raise ValueError("Stock E4B requires a fixed depth-1 rollout")
    if guided and (args.teacher is None or (not student_reference and args.reference is None)):
        raise ValueError("Guidance requires --teacher and, in checkpoint mode, --reference.")
    if guided or token_opd:
        verify_vocabularies(args.student, args.teacher, args.reference)
    previous = args.student / "oprd_update.json"
    state = json.loads(previous.read_bytes()) if previous.exists() else {}
    if state.get("round", -1) >= manifest["step"]:
        raise ValueError("This checkpoint already consumed this or a later round")
    update = state.get("update", 0) + 1
    negative_scale = args.strength * (1 if args.warmup == 1 else min((update - 1) / (args.warmup - 1), 1))
    if args.negative_scale is not None:
        negative_scale = args.negative_scale
    updater_started = monotonic()
    opd_scores = None
    if parallel_opd_teacher and torch.device(args.devices[0]).type == "cuda" and torch.cuda.device_count() > 1:
        from transformers import AutoConfig  # noqa: PLC0415

        from competition.gemma12b.mixed_rl.halo_round import opd_teacher_jobs, score_opd_teacher  # noqa: PLC0415

        student_config = AutoConfig.from_pretrained(args.student, local_files_only=True)
        devices = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())]
        prefixes, jobs = opd_teacher_jobs(
            rows, student_config, prefix_reuse=args.prefix_reuse, student_workers=len(devices) - 1
        )
        print(f"OPD teacher scoring {len(prefixes)} prefixes on {len(devices)} GPUs", flush=True)
        opd_scores = score_opd_teacher(args.teacher, prefixes, jobs, devices)
        torch.cuda.empty_cache()
        print(json.dumps(opd_scores.metrics), flush=True)
    backprop = {"full_loop_backprop": args.full_loop_backprop, "last_pass_backprop": args.last_pass_backprop}
    student = load_gemma(args.student, args.devices[0], frozen=False, **backprop)
    prepare_student(student, **backprop)
    inline_teacher = guided or (token_opd and opd_scores is None)
    teacher = load_gemma(args.teacher, args.devices[1], frozen=True) if inline_teacher else None
    reference = load_gemma(args.reference, args.devices[2], frozen=True) if guided and not student_reference else None
    saved_optimizer = args.student / "optimizer.pt" if previous.exists() else None
    optimizer = load_optimizer(student, args.lr, args.weight_decay, saved_optimizer)
    if halo_trainer and guided and (not student_reference or args.guidance_direction != "reverse-kl"):
        raise ValueError("Halo OPRD requires detached student reference and reverse-KL guidance.")
    replicas = []
    if args.parallel_students and torch.cuda.is_available() and torch.cuda.device_count() > 1:
        occupied = {
            model.get_input_embeddings().weight.device for model in (student, teacher, reference) if model is not None
        }
        available = [
            f"cuda:{i}" for i in range(torch.cuda.device_count()) if torch.device(f"cuda:{i}") not in occupied
        ]
        active_turns = len(rows) if token_opd else sum(bool(r.advantage) for r in rows)
        for device in available[: max(0, active_turns - 1)]:
            replica = load_gemma(args.student, device, frozen=False, **backprop)
            prepare_student(replica, **backprop)
            replicas.append(replica)
    used_devices = {
        model.get_input_embeddings().weight.device
        for model in (student, teacher, reference, *replicas)
        if model is not None and model.get_input_embeddings().weight.is_cuda
    }
    for device in used_devices:
        torch.cuda.reset_peak_memory_stats(device)
    started = monotonic()
    if halo_trainer:
        # Ray and the environment clients are required only by the Halo trainer.
        from transformers import AutoTokenizer  # noqa: PLC0415

        from competition.gemma12b.mixed_rl.halo_round import train_receipt_round  # noqa: PLC0415

        with TemporaryDirectory() as training_output:
            metrics = train_receipt_round(
                student,
                teacher,
                optimizer,
                rows,
                strength=args.strength,
                negative_scale=negative_scale,
                chunk_tokens=args.chunk_tokens,
                support_top_k=args.support_top_k,
                prefix_reuse=args.prefix_reuse,
                output_dir=Path(training_output),
                processing_class=AutoTokenizer.from_pretrained(args.student, local_files_only=True),
                tiled_head=stock and not guided,
                replicas=replicas,
                replay_offload=args.replay_offload,
                token_opd=token_opd,
                opd_scores=opd_scores,
                **({"replay_exchange": replay_exchange} if replay_exchange is not None else {}),
            )
    else:
        metrics = update_round(
            student,
            teacher,
            reference,
            optimizer,
            rows,
            strength=args.strength,
            negative_scale=negative_scale,
            chunk_tokens=args.chunk_tokens,
            support_top_k=args.support_top_k,
            replicas=replicas,
            guidance_direction=args.guidance_direction,
            prefix_reuse=args.prefix_reuse,
            replay_offload=args.replay_offload,
        )
    if not metrics["updated"]:
        print(json.dumps(metrics))
        return
    replay_seconds = monotonic() - started
    if opd_scores is not None:
        metrics["student_replay_seconds"] = replay_seconds
        metrics["updater_compute_seconds"] = monotonic() - updater_started
        replay_seconds += metrics["teacher_scoring_seconds"]
    report = {
        **metrics,
        "replay_seconds": replay_seconds,
        "peak_allocated_gib": {
            str(device): torch.cuda.max_memory_allocated(device) / 2**30 for device in used_devices
        },
        "peak_reserved_gib": {str(device): torch.cuda.max_memory_reserved(device) / 2**30 for device in used_devices},
        "longest_prefix_tokens": max(len(r.prompt_token_ids) + len(r.token_ids) - 1 for r in rows),
        "student_devices": [str(m.get_input_embeddings().weight.device) for m in (student, *replicas)],
        "round": manifest["step"],
        "policy": manifest["policy"],
        "update": update,
        "teacher": str(args.teacher) if args.teacher is not None else None,
        "reference": str(args.reference) if args.reference is not None else None,
        "reference_source": args.reference_source if guided or not stock else None,
        "guidance_direction": args.guidance_direction if guided or not stock else None,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "lambda_plus": args.strength,
        "lambda_minus": negative_scale,
        "support_top_k": args.support_top_k,
        "loop_backprop_passes": getattr(student.config, "loop_backprop_passes", None),
    }
    if routing.get("strategy") == FIXED_DEPTH_ROUTING:
        depth = fixed_depth(routing["depth_counts"])
        if not stock:
            student.set_loop_passes(depth)
        report["loop_num_passes"] = depth
    if getattr(args, "verify_replay_only", False):
        print(json.dumps(report), flush=True)
        if report.get("shared_replay", {}).get("status") != "verified":
            raise RuntimeError("Auxiliary gradient parity was not verified. No checkpoint was written.")
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as directory:
        target = Path(directory) / "checkpoint"
        student.save_pretrained(target)
        if stock:
            preserve_stock_e4b_shared_kv(args.student, target)
        module = modeling_file(student.config.to_dict())
        implementation = args.student
        if (args.full_loop_backprop or args.last_pass_backprop) and module == "modeling_looped_e4b.py":
            implementation = Path(__file__).resolve().parents[1] / "looped"
        if module is not None:
            for name in ("loop_readers.py", module):
                shutil.copyfile(implementation / name, target / name)
            layout = implementation / "inkling_layout.py"
            if layout.is_file():
                shutil.copyfile(layout, target / layout.name)
        for name in ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json", "processor_config.json"):
            shutil.copyfile(args.student / name, target / name)
        torch.save(optimizer.state_dict(), target / "optimizer.pt")
        (target / "oprd_update.json").write_bytes(canonical(report))
        target.rename(args.output)
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("revision").add_argument("student", type=Path)
    train = sub.add_parser("update")
    for field in ("round", "graded", "receipts", "student", "output"):
        train.add_argument(f"--{field}", type=Path, required=True)
    train.add_argument("--teacher", type=Path)
    train.add_argument("--reference", type=Path)
    train.add_argument("--token-opd", action="store_true", help="Use the frozen teacher's sampled-token OPD advantage")
    train.add_argument(
        "--parallel-opd-teacher",
        action="store_true",
        help="Score the sampled OPD tokens on all GPUs before student replay.",
    )
    train.add_argument(
        "--reference-source",
        choices=("checkpoint", "student"),
        default="checkpoint",
        help="Subtract frozen reference logits or reuse the current student's detached logits.",
    )
    train.add_argument(
        "--guidance-direction",
        choices=("logit-delta", "reverse-kl"),
        default="logit-delta",
        help="Use the centered logit difference or the reverse-KL descent direction on the selected support.",
    )
    train.add_argument(
        "--devices", nargs=3, default=["cuda:0", "cuda:1", "cuda:2"], metavar=("STUDENT", "TEACHER", "REFERENCE")
    )
    train.add_argument("--lr", type=float, required=True)
    train.add_argument("--update-trainer", choices=("legacy", "halo"), default="legacy")
    train.add_argument("--weight-decay", type=float, default=0.0)
    train.add_argument("--require-full-sampling", action="store_true")
    train.add_argument("--support-top-k", type=int, default=10)
    train.add_argument(
        "--negative-scale", type=float, help="Absolute negative-branch coefficient; overrides its warm-up"
    )
    backward = train.add_mutually_exclusive_group()
    backward.add_argument("--full-loop-backprop", action="store_true")
    backward.add_argument("--last-pass-backprop", action="store_true")
    train.add_argument("--parallel-students", action="store_true", help="Replay disjoint calls on spare student GPUs")
    train.add_argument("--shared-replay", choices=("off", "verify", "offload", "balanced"), default="off")
    train.add_argument(
        "--verify-replay-only", action="store_true", help="Run an isolated replay comparison without saving any weights"
    )
    train.add_argument("--strength", type=float, default=0.5)
    train.add_argument(
        "--warmup", type=int, default=45, help="Optimizer updates for negative alignment to reach full strength"
    )
    train.add_argument("--chunk-tokens", type=int, default=128)
    train.add_argument(
        "--prefix-reuse",
        choices=("all", "nested", "frozen", "off"),
        default="all",
        help="Reuse nested forwards and frozen K/V (all), only nested forwards, only frozen scoring, or disable reuse.",
    )
    train.add_argument(
        "--replay-offload",
        choices=("adaptive", "host"),
        default="adaptive",
        help="Keep tested long calls on secondary GPUs with sufficient memory, or always offload long calls to host.",
    )
    run(parser.parse_args())
