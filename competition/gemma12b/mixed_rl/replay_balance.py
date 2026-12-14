"""Two equal hosts share the original replay objective and one global reduction and optimizer step."""

import math
from time import monotonic

import torch

from competition.gemma12b.mixed_rl.oprd_update import merge_replay_gradients
from competition.gemma12b.mixed_rl.pool import canonical, digest


def layout(model):
    return digest(
        canonical([(n, list(p.shape), str(p.dtype)) for n, p in model.named_parameters() if p.grad is not None])
    )


@torch.no_grad()
def compare(model, replica):
    """Compare before clipping. Accumulate bounded FP32 chunks into FP64 scalars, including near-zero rows."""
    totals = torch.zeros(3, device=model.device, dtype=torch.float64)
    for (name, x), (key, y) in zip(model.named_parameters(), replica.named_parameters(), strict=True):
        if key != name or (x.grad is None) != (y.grad is None):
            raise ValueError("Mismatched gradient sets")
        if x.grad is None:
            continue
        for a, b in zip(x.grad.flatten().split(2**22), y.grad.flatten().split(2**22), strict=True):
            u, v = a.float(), b.to(x.device).float()
            totals += torch.stack([u.square().sum(), v.square().sum(), (u - v).square().sum()])
    first, second, error = totals.tolist()
    if min(first, second) <= 0 or not all(map(math.isfinite, (first, second, error))):
        raise ValueError("No finite nonzero aggregate to compare")
    return {
        "relative_l2": math.sqrt(error / first),
        "norm_ratio": math.sqrt(second / first),
        "cosine": 1 - (error - (math.sqrt(first) - math.sqrt(second)) ** 2) / (2 * math.sqrt(first * second)),
    }


def accepted(stats):
    """A conservative placement decision, never an assertion of bitwise identity or downstream quality."""
    return (
        stats["cosine"] >= 0.999
        and stats["relative_l2"] <= 0.05
        and abs(stats["norm_ratio"] - 1) <= 0.02
        and stats["loss_matches"]
        and stats["counts_match"]
        and stats["expected_seconds"] <= 0.85 * stats["local_seconds"]
    )


def _combine(shards):
    first = shards[0]
    for shard in shards[1:]:
        first.jobs.extend(shard.jobs)
        first.counts.add_(shard.counts.to(first.counts.device))
        for key in ("resident", "offloaded", "forward_ooms", "shard_ooms"):
            setattr(first.memory, key, getattr(first.memory, key) + getattr(shard.memory, key))
        if first.frozen_replay is not None:
            for key in ("forward_calls", "input_tokens", "cache_hits"):
                other, target = shard.frozen_replay, first.frozen_replay
                setattr(target, key, getattr(target, key) + getattr(other, key))
    return first


def auxiliary(trainer, waves):
    """For the first audit run both halves sequentially on the helper, retaining no optimizer state."""
    losses, reports, times = [], [], []
    snapshot = {}
    for number, shards in enumerate(waves):
        trainer.shards = shards
        for shard in shards:
            shard.model.zero_grad(set_to_none=True)
        model = shards[0].model
        start = monotonic()
        losses.append(trainer._train_local(model, None))
        if model.device.type == "cuda":
            torch.cuda.synchronize(model.device)
        times.append(monotonic() - start)
        if len(waves) == 2 and number == 0:
            snapshot = {
                k: v.grad.detach().cpu().clone() if v.grad.device.type == "cpu" else v.grad.detach().cpu()
                for k, v in model.named_parameters()
                if v.grad is not None
            }
        reports.extend(shards)
        # The next half begins with a fresh, empty per-replica frozen prefix cache.
        for shard in shards:
            if shard.frozen_replay is not None:
                shard.frozen_replay.cache = shard.frozen_replay.anchor_hidden = shard.frozen_replay.anchor = None
    if snapshot:
        for k, p in model.named_parameters():
            if k in snapshot:
                first = snapshot.pop(k).to(p.device)
                if p.grad is not None:
                    first.add_(p.grad)
                p.grad = first
    result = _combine(reports)
    result.elapsed = sum(times)
    result.wave_seconds = times
    return result, sum(losses), trainer.action_count


def train_balanced(trainer, model, peer):
    """Reduce each half before a single ordered add. A failed half is replaced by a full local recomputation."""
    audit = peer.mode == "calibrate"
    start = monotonic()
    loss = trainer._train_local(model, None)
    if model.device.type == "cuda":
        torch.cuda.synchronize(model.device)
    local_seconds = monotonic() - start
    remote = trainer.remote_shard
    try:
        if audit:
            peer.offer["layout"] = layout(model)
        other = peer.consume(remote, trainer.action_count, None)
        if audit:
            detail = compare(model, remote.model)
            counts = sum(s.counts.to(model.device) for s in trainer.shards)
            times = peer.report["wave_seconds"]
            if len(times) != 2 or not all(math.isfinite(t) and t > 0 for t in times):
                raise ValueError("Missing half timings")
            # Excess time until the file arrives also includes any slower peer startup.
            lag = max(0.0, local_seconds + peer.report["wait_seconds"] - sum(times) - peer.report["write_seconds"])
            detail.update(
                loss_matches=math.isclose(loss.item(), other.item(), rel_tol=1e-4, abs_tol=1e-5),
                counts_match=torch.equal(counts, remote.counts.to(model.device)),
                local_seconds=local_seconds,
                expected_seconds=max(times) + lag + peer.report["write_seconds"] + peer.report["read_seconds"],
            )
            peer.report.update(
                status="calibrated" if accepted(detail) else "rejected", layout=peer.offer["layout"], **detail
            )
            remote.model.zero_grad(set_to_none=True)
            return loss
        if len(peer.report["wave_seconds"]) != 1:
            raise ValueError("Expected a single auxiliary half")
    except Exception as exc:
        peer.report.update(status="local_fallback", reason=str(exc)[:300])
        remote.model.zero_grad(set_to_none=True)
        if audit:
            return loss
        # No incoming tensor has been added to the primary yet. Discard its partial gradients and counters.
        for shard in trainer.shards:
            shard.model.zero_grad(set_to_none=True)
        trainer.shards = trainer.local_fallback()
        return trainer._train_local(model, None)
    # Never retry a failed partial reduction. Fail this update before checkpoint publication.
    merge_replay_gradients(model, remote.model)
    trainer.shards = [*trainer.shards, remote]
    peer.report.update(status="balanced", local_seconds=local_seconds)
    return loss + other.to(model.device)
