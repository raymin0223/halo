"""Apply one verifier-driven OPRD update to the frozen round's Inkling student."""

# ruff: noqa: T201

import argparse
import json
import math
import shutil
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic

import torch

from competition.gemma12b.mixed_rl.oprd import guided_logits, student_support
from competition.gemma12b.mixed_rl.oprd_offload import offload_replay_checkpoints
from competition.gemma12b.mixed_rl.oprd_replay import policy_revision, replay_rows
from competition.gemma12b.mixed_rl.oprd_scoring import (
    active_hidden,
    load_gemma,
    project_logits,
    selected_logits,
    verify_vocabularies,
)
from competition.gemma12b.mixed_rl.pool import canonical, lines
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


def partition_replay(rows, workers, *, distribute_offloaded=False):
    """Assign whole calls deterministically. Prefer replicas without Adam state for long contexts."""
    if workers == 1:
        return [rows]
    assignment = [0] * len(rows)
    loads = [0.0] * workers
    scheduled = []
    for i, row in enumerate(rows):
        actions = len(row.token_ids)
        length = len(row.prompt_token_ids) + actions - 1
        depth = row.loop_num_passes
        offload = length > GPU_CHECKPOINT_TOKENS
        # Global attention grows quadratically with context. Replaying an assistant action also
        # projects the vocabulary; longer multi-pass calls transfer their checkpoint boundaries.
        weight = length * (1 + depth) * (1 + length / GPU_CHECKPOINT_TOKENS) + 2 * actions
        if offload:
            weight += 0.5 * length * (depth - 1)
        scheduled.append((offload, weight, i))
    offload_workers = range(1, workers) if distribute_offloaded else (workers - 1,)
    # Allocate long calls first so they count against the assigned replica's remaining capacity.
    for offload, weight, i in sorted(scheduled, key=lambda item: item[:2], reverse=True):
        candidates = offload_workers if offload else range(workers)
        worker = min(candidates, key=loads.__getitem__)
        assignment[i] = worker
        loads[worker] += weight
    # Retain the previous within-replica order (including input order for equal weights).
    partitions = [[] for _ in range(workers)]

    def replay_order(i):
        row = rows[i]
        return (len(row.prompt_token_ids) + len(row.token_ids)) * (1 + row.loop_num_passes)

    for i in sorted(range(len(rows)), key=replay_order, reverse=True):
        partitions[assignment[i]].append(rows[i])
    return partitions


def accumulate_rows(
    student,
    teacher,
    reference,
    rows,
    *,
    total,
    strength,
    negative_scale,
    chunk_tokens,
    support_top_k,
    guidance_direction,
    locks,
):
    device = student.get_input_embeddings().weight.device
    statistics = torch.zeros(3, device=device)
    use_teacher = strength > 0 or negative_scale > 0
    last_report = monotonic()
    action_tokens = 0
    for index, row in enumerate(rows, start=1):
        if index == 1:
            print(
                f"Replay {device}: {len(rows)} calls, {sum(len(r.token_ids) for r in rows)} sampled tokens", flush=True
            )
        # Predictor p-1 scores the first sampled action. The final action need not enter the backbone.
        ids = torch.tensor([row.prompt_token_ids + row.token_ids[:-1]], dtype=torch.long)
        positions = torch.arange(len(row.prompt_token_ids) - 1, ids.size(1))
        inputs = {"input_ids": ids}
        if use_teacher:
            with torch.no_grad():
                with locks[0]:
                    teacher_hidden = active_hidden(teacher, inputs, positions)
                if reference is not None:
                    with locks[1]:
                        reference_hidden = active_hidden(reference, inputs, positions)
        # Deep replay at 32K already uses 137 GiB including Adam state on a B200. Keep
        # checkpoint boundaries on the host for longer calls, preserving all sampled tokens.
        offload = device.type == "cuda" and ids.size(1) > GPU_CHECKPOINT_TOKENS
        with offload_replay_checkpoints() if offload else nullcontext():
            hidden = active_hidden(student, inputs, positions, depth=row.loop_num_passes)
        hidden_grad = torch.empty_like(hidden)
        actions = torch.tensor(row.token_ids, device=device)
        old = torch.tensor(row.token_logprobs, device=device, dtype=torch.float32)
        for start in range(0, len(actions), chunk_tokens):
            chunk = slice(start, start + chunk_tokens)
            leaf = hidden[chunk].detach().requires_grad_()
            logits = project_logits(student, leaf).float()
            sampled = actions[chunk]
            if use_teacher:
                support = student_support(logits, sampled, topk=support_top_k)
                t = selected_logits(teacher, teacher_hidden[chunk], support)
                r = (
                    logits.detach().gather(-1, support)
                    if reference is None
                    else selected_logits(reference, reference_hidden[chunk], support)
                )
                logits = guided_logits(
                    logits,
                    t,
                    r,
                    support,
                    strength=strength,
                    negative_scale=negative_scale,
                    guidance_direction=guidance_direction,
                )
            new = sampled_logps(logits, sampled, row.top_k, row.top_p)
            ratio = (new - old[chunk]).exp()
            gain = torch.minimum(ratio * row.advantage, ratio.clamp(0.80, 1.28) * row.advantage)
            loss = -gain.sum() / total
            loss.backward()
            with torch.no_grad():
                hidden_grad[chunk].copy_(leaf.grad)
                statistics[0] += loss
                statistics[1] += ((ratio < 0.80) | (ratio > 1.28)).sum()
                statistics[2] += torch.isneginf(new).sum()
        # Vocabulary-sized intermediates are gone; run the transformer backward just once per call.
        hidden.backward(hidden_grad)
        action_tokens += len(row.token_ids)
        now = monotonic()
        if now - last_report >= 60 or index == len(rows):
            print(f"Replay {device}: {index}/{len(rows)} calls, {action_tokens} sampled tokens processed", flush=True)
            last_report = now
    return statistics.detach()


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
    total = sum(len(r.token_ids) for r in rows)
    active = [row for row in rows if row.advantage]
    if not total or not active:
        return {"updated": False, "tokens": 0}
    guided = strength > 0 or negative_scale > 0
    if guided and teacher is None:
        raise ValueError("Gradient guidance requires a frozen teacher.")
    optimizer.zero_grad(set_to_none=True)
    models = (student, *replicas)[: len(active)]
    partitions = partition_replay(active, len(models), distribute_offloaded=guided and reference is None)
    locks = (Lock(), Lock())

    def worker_step(index):
        model = models[index]
        device = model.get_input_embeddings().weight.device
        with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
            if index:
                model.zero_grad(set_to_none=True)
            return accumulate_rows(
                model,
                teacher,
                reference,
                partitions[index],
                total=total,
                strength=strength,
                negative_scale=negative_scale,
                chunk_tokens=chunk_tokens,
                support_top_k=support_top_k,
                guidance_direction=guidance_direction,
                locks=locks,
            )

    if len(models) == 1:
        statistics = worker_step(0)
    else:
        with ThreadPoolExecutor(len(models)) as pool:
            statistics, *rest = pool.map(worker_step, range(len(models)))
        for other, metrics in zip(models[1:], rest, strict=True):
            statistics += metrics.to(statistics.device)
            for (name, target), (source_name, source) in zip(
                student.named_parameters(), other.named_parameters(), strict=True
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
    norm = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0, error_if_nonfinite=True)
    loss, clipped, unsupported = statistics.tolist()
    if not math.isfinite(loss):
        raise FloatingPointError("Nonfinite GRPO loss")
    optimizer.step()
    return {
        "updated": True,
        "tokens": total,
        "loss": loss,
        "clip_fraction": clipped / total,
        "outside_sampling_support": int(unsupported),
        "grad_norm": norm.item(),
    }


def run(args):
    if args.command == "revision":
        print(policy_revision(args.student))
        return
    student_reference = args.reference_source == "student"
    if args.guidance_direction == "reverse-kl" and not student_reference:
        raise ValueError("--guidance-direction reverse-kl requires --reference-source student.")
    if student_reference and args.reference is not None:
        raise ValueError("Pass --reference only with --reference-source checkpoint.")
    manifest = json.loads(args.round.read_bytes())
    graded = json.loads(args.graded.read_bytes())
    if policy_revision(args.student) != manifest["policy"]:
        raise ValueError("Student checkpoint differs from the policy that generated the round")
    rows = replay_rows(manifest, graded, lines(args.receipts), require_full_sampling=args.require_full_sampling)
    if not rows:
        print('{"updated": false, "tokens": 0}')
        return
    if args.output.exists() or args.output.resolve().is_relative_to(args.student.resolve()):
        raise ValueError("Choose a new sibling directory for the updated checkpoint")
    if not math.isfinite(args.lr) or args.lr <= 0 or args.warmup < 1:
        raise ValueError("Learning rate and negative-branch warm-up must be positive")
    if not all(math.isfinite(x) and x >= 0 for x in (args.strength, args.negative_scale or 0)):
        raise ValueError("OPRD branch strengths must be finite and nonnegative")
    guided = bool(args.strength or args.negative_scale)
    if guided:
        if args.teacher is None or (not student_reference and args.reference is None):
            raise ValueError("Guidance requires --teacher and, in checkpoint mode, --reference.")
        verify_vocabularies(args.student, args.teacher, args.reference)
    previous = args.student / "oprd_update.json"
    state = json.loads(previous.read_bytes()) if previous.exists() else {}
    if state.get("round", -1) >= manifest["step"]:
        raise ValueError("This checkpoint already consumed this or a later round")
    update = state.get("update", 0) + 1
    negative_scale = args.strength * (1 if args.warmup == 1 else min((update - 1) / (args.warmup - 1), 1))
    if args.negative_scale is not None:
        negative_scale = args.negative_scale
    student = load_gemma(args.student, args.devices[0], frozen=False)
    if getattr(student.config, "loop_variant", None) != "inkling":
        raise ValueError("This mixed round expects the Inkling student")
    if args.full_loop_backprop:
        student.requires_grad_(True)
        student.set_loop_backprop_passes(0)
    student.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    teacher = load_gemma(args.teacher, args.devices[1], frozen=True) if guided else None
    reference = load_gemma(args.reference, args.devices[2], frozen=True) if guided and not student_reference else None
    named = dict(student.named_parameters())
    optimizer = AdamWBF16([{"params": list(named.values()), "param_names": list(named)}], lr=args.lr, weight_decay=0.0)
    if previous.exists():
        optimizer.load_state_dict(
            torch.load(args.student / "optimizer.pt", mmap=True, weights_only=True, map_location="cpu")
        )
        for group in optimizer.param_groups:
            group["lr"] = args.lr
    replicas = []
    if args.parallel_students and torch.cuda.is_available() and torch.cuda.device_count() > 1:
        occupied = {
            model.get_input_embeddings().weight.device for model in (student, teacher, reference) if model is not None
        }
        available = [
            f"cuda:{i}" for i in range(torch.cuda.device_count()) if torch.device(f"cuda:{i}") not in occupied
        ]
        for device in available[: max(0, sum(bool(r.advantage) for r in rows) - 1)]:
            replica = load_gemma(args.student, device, frozen=False)
            if args.full_loop_backprop:
                replica.requires_grad_(True)
                replica.set_loop_backprop_passes(0)
            replica.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
            replicas.append(replica)
    used_devices = {
        model.get_input_embeddings().weight.device
        for model in (student, teacher, reference, *replicas)
        if model is not None and model.get_input_embeddings().weight.is_cuda
    }
    for device in used_devices:
        torch.cuda.reset_peak_memory_stats(device)
    started = monotonic()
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
    )
    report = {
        **metrics,
        "replay_seconds": monotonic() - started,
        "peak_allocated_gib": {
            str(device): torch.cuda.max_memory_allocated(device) / 2**30 for device in used_devices
        },
        "longest_prefix_tokens": max(len(r.prompt_token_ids) + len(r.token_ids) - 1 for r in rows),
        "student_devices": [str(m.get_input_embeddings().weight.device) for m in (student, *replicas)],
        "round": manifest["step"],
        "policy": manifest["policy"],
        "update": update,
        "teacher": str(args.teacher),
        "reference": str(args.reference) if args.reference is not None else None,
        "reference_source": args.reference_source,
        "guidance_direction": args.guidance_direction,
        "lr": args.lr,
        "lambda_plus": args.strength,
        "lambda_minus": negative_scale,
        "support_top_k": args.support_top_k,
        "loop_backprop_passes": student.config.loop_backprop_passes,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as directory:
        target = Path(directory) / "checkpoint"
        student.save_pretrained(target)
        for name in (
            "loop_readers.py",
            "modeling_looped_gemma.py",
            "chat_template.jinja",
            "tokenizer.json",
            "tokenizer_config.json",
            "processor_config.json",
        ):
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
    train.add_argument("--require-full-sampling", action="store_true")
    train.add_argument("--support-top-k", type=int, default=10)
    train.add_argument(
        "--negative-scale", type=float, help="Absolute negative-branch coefficient; overrides its warm-up"
    )
    train.add_argument("--full-loop-backprop", action="store_true")
    train.add_argument("--parallel-students", action="store_true", help="Replay disjoint calls on spare student GPUs")
    train.add_argument("--strength", type=float, default=0.5)
    train.add_argument(
        "--warmup", type=int, default=45, help="Optimizer updates for negative alignment to reach full strength"
    )
    train.add_argument("--chunk-tokens", type=int, default=128)
    run(parser.parse_args())
