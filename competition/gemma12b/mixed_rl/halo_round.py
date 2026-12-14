"""Train immutable mixed-RL rollout receipts through Halo environmental GRPO."""

import logging
import math
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from threading import Event, Lock, local
from time import monotonic

import torch
from datasets import Dataset
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.checkpoint import checkpoint
from torch.utils.data import SequentialSampler
from transformers import Trainer
from trl import GRPOConfig

from competition.gemma12b.mixed_rl.oprd_attention import long_replay_attention
from competition.gemma12b.mixed_rl.oprd_prefix import ReplayPrefix, can_reuse_prefixes, replay_prefixes
from competition.gemma12b.mixed_rl.oprd_prefix_cache import FrozenPrefixReplay
from competition.gemma12b.mixed_rl.oprd_scoring import guide_student_logits, load_gemma, project_logits
from competition.gemma12b.mixed_rl.oprd_update import (
    ReplayMemory,
    _frozen_jobs,
    _replay_cost,
    _student_hidden,
    _turn_positions,
    merge_replay_gradients,
    partition_replay,
)
from competition.gemma12b.native_e4b import STOCK_E4B_ARCHITECTURE
from halo.configs.grpo_environmental import AsyncRolloutConfig
from halo.distributed.parallelism_config import ParallelismConfig
from halo.environments.environment_base import EnvironmentBase
from halo.kernels.head_logprobs import chunked_head_logprobs
from halo.kernels.logprobs import selective_logprobs
from halo.models.attention.backend_setup import patch_sdpa_for_wide_heads
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer

logger = logging.getLogger(__name__)


class ReceiptGRPOConfig(GRPOConfig):
    @property
    def n_gpu(self):
        # The trainer's optimizer owns the primary policy; replay shards place their own replicas.
        return int(self.device.type == "cuda")


class ReceiptEnvironment(EnvironmentBase):
    """The mixed-domain controller has already run and verified every episode."""

    def _reset_single(self, prompt, context=None):
        raise RuntimeError("Receipt training requires the controller's completed episodes.")

    def _step_single(self, trajectory, action, context=None):
        raise RuntimeError("Receipt training requires the controller's completed episodes.")

    def _grade_episode(self, trajectory, context=None):
        raise RuntimeError("Receipt training requires the controller's completed episodes.")


@dataclass
class ReplayShard:
    model: torch.nn.Module
    jobs: list[tuple[ReplayPrefix, int]]
    frozen_replay: FrozenPrefixReplay | None
    memory: ReplayMemory
    counts: torch.Tensor
    opd_advantage_sum: torch.Tensor | None = None
    elapsed: float = 0.0
    wave_seconds: list[float] | None = None


@dataclass
class OPDTeacherScores:
    prefixes: list[ReplayPrefix]
    logps: dict[int, torch.Tensor]
    metrics: dict


class ReceiptGRPOTrainer(DistributedAsyncEnvironmentalGRPOTrainer):
    """Keep Halo's optimizer loop and TRL's loss, scoring the controller's exact sampled turns."""

    SYNCS_TO_EXTERNAL_GENERATOR = False

    def __init__(self, *args, shards, action_count, score, chunk_tokens, token_opd=False, opd_scores=None, **kwargs):
        self.shards = shards
        self.action_count = action_count
        self.score = score
        self.chunk_tokens = chunk_tokens
        self.token_opd = token_opd
        self.opd_scores = opd_scores
        self.teacher_lock = Lock()
        self.replay_cancelled = Event()
        self.replay = local()
        super().__init__(*args, **kwargs)

    def _finish_on_policy_init(self):
        # The controller binds receipts to a reloaded checkpoint before constructing this trainer.
        self._configure_distributed_modes()
        self._validate_held_reference_model()
        self._reject_unreproducible_chunked_head()
        self._disable_dropout_for_onpolicy()
        if self.accelerator.num_processes != 1:
            raise ValueError("This checkpoint-backed updater expects one Halo trainer process.")

    def _init_async_components(self):
        # Rollout servers have been stopped before the controller starts this one-round trainer.
        self._async_components_started = True

    def get_train_dataloader(self):
        # The controller already collected a round. One loader batch triggers one optimizer step over its shards.
        return Trainer.get_train_dataloader(self)

    def _get_train_sampler(self, dataset=None):
        return SequentialSampler(self.train_dataset if dataset is None else dataset)

    def _prepare_inputs(self, batch):
        shard = self.replay.shard
        index = batch[0]
        prefix, anchor_length = shard.jobs[index]
        device = shard.model.device
        actions = torch.cat([torch.tensor(turn.token_ids) for turn in prefix.turns]).to(device)
        old = torch.cat([torch.tensor(turn.token_logprobs, dtype=torch.float32) for turn in prefix.turns]).to(device)
        if self.token_opd:
            if self.opd_scores is None:
                positions = torch.cat([_turn_positions(turn) for turn in prefix.turns])
                advantages = self._distillation_advantage(shard, prefix, positions, anchor_length, actions, old)
            else:
                advantages = self.opd_scores.logps[id(prefix)].to(device) - old
            shard.opd_advantage_sum.add_(advantages.sum())
        else:
            advantages = torch.cat([torch.full((len(turn.token_ids),), turn.advantage) for turn in prefix.turns]).to(
                device
            )
        prompt = torch.tensor([[prefix.input_ids[0]]], device=device)
        return {
            "replay_index": index,
            "prompt_ids": prompt,
            "prompt_mask": torch.ones_like(prompt),
            "completion_ids": actions.unsqueeze(0),
            "completion_mask": torch.ones_like(actions).unsqueeze(0),
            "old_per_token_logps": old.unsqueeze(0),
            "advantages": advantages.unsqueeze(0),
            "num_items_in_batch": torch.tensor(self.action_count, device=device),
        }

    @torch.no_grad()
    def _distillation_advantage(self, shard, prefix, positions, anchor_length, actions, old):
        teacher = shard.frozen_replay.model
        device = teacher.get_input_embeddings().weight.device
        with self.teacher_lock, torch.cuda.device(device) if device.type == "cuda" else nullcontext():
            hidden = shard.frozen_replay(prefix.input_ids, positions, anchor_length)
            teacher_logps, _ = tiled_logprobs(teacher, hidden, actions.to(device), compute_entropy=False)
        # The behavior log-probabilities and frozen teacher make this a fixed advantage for Halo's update.
        return teacher_logps.to(old.device) - old

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        self.replay.batch = inputs
        try:
            return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        finally:
            self.replay.batch = None

    def _run_shard(self, shard):
        self.replay.shard = shard
        device = shard.model.device
        started = monotonic()
        try:
            with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
                return self._accumulate_with_offload_retry(shard)
        except Exception:
            self.replay_cancelled.set()
            logger.exception("Halo GRPO shard on %s failed", device)
            raise
        finally:
            shard.elapsed = monotonic() - started

    def _accumulate_with_offload_retry(self, shard):
        try:
            return self._accumulate_shard(shard)
        except torch.cuda.OutOfMemoryError:
            if not shard.memory.resident:
                raise
        # The failed shard has not contributed gradients to the primary student.
        torch.cuda.synchronize(shard.model.device)
        shard.model.zero_grad(set_to_none=True)
        shard.counts.zero_()
        if shard.opd_advantage_sum is not None:
            shard.opd_advantage_sum.zero_()
        shard.memory = ReplayMemory(forward_ooms=shard.memory.forward_ooms, shard_ooms=1)
        torch.cuda.empty_cache()
        return self._accumulate_shard(shard)

    def _accumulate_shard(self, shard):
        device = shard.model.device
        total = torch.zeros((), device=device)
        stock = getattr(shard.model.config, "architectures", None) == [STOCK_E4B_ARCHITECTURE]
        use_long_attention = self.token_opd or (stock and shard.frozen_replay is not None)
        for index in range(len(shard.jobs)):
            if self.replay_cancelled.is_set():
                break
            if index and index % 64 == 0:
                print(f"Halo GRPO {device}: {index}/{len(shard.jobs)} prefixes complete", flush=True)  # noqa: T201
            # Transformers runs backward per prefix using Halo's loss. Each worker's whole shard is independent.
            prefix, _ = shard.jobs[index]
            attention = (
                long_replay_attention(shard.model, len(prefix.input_ids)) if use_long_attention else nullcontext()
            )
            with attention:
                total += Trainer.training_step(self, shard.model, [index])
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return total

    def training_step(self, model, inputs, num_items_in_batch=None):
        peer = getattr(self, "replay_exchange", None)
        if peer is not None and (len(self.shards) != peer.offer["width"] or len(self.shards) < 2):
            peer = None
        if peer is not None and peer.mode in ("calibrate", "balanced"):
            from competition.gemma12b.mixed_rl.replay_balance import train_balanced  # noqa: PLC0415

            return train_balanced(self, model, peer)
        return self._train_local(model, peer)

    def _train_local(self, model, peer):
        local = self.shards[:-1] if peer is not None and peer.mode == "offload" else self.shards
        if len(local) == 1:
            losses = [self._run_shard(local[0])]
        else:
            with ThreadPoolExecutor(len(local)) as pool:
                losses = list(pool.map(self._run_shard, local))
        if peer is not None:
            last = self.shards[-1]
            verify = len(local) == len(self.shards)
            try:
                remote_loss = peer.consume(last, self.action_count, losses[-1] if verify else None)
            except Exception as exc:
                # No remote tensor has been reduced into the primary gradient at this point.
                logger.warning("Rejected auxiliary replay. Keeping the local update: %s", exc)
                peer.report.update(status="local_fallback", reason=str(exc)[:300])
                if not verify:
                    last.model.zero_grad(set_to_none=True)
                    last.counts.zero_()
                    losses.append(self._run_shard(last))
            else:
                if not verify:
                    losses.append(remote_loss)
        # The inherited optimizer loop clips and updates once, after every shard has contributed.
        for shard in self.shards[1:]:
            merge_replay_gradients(model, shard.model)
        return sum(loss.to(model.device) for loss in losses)

    def _get_per_token_logps_and_entropies(self, model, input_ids, attention_mask, logits_to_keep, *args, **kwargs):
        batch = getattr(self.replay, "batch", None)
        if batch is None:
            return super()._get_per_token_logps_and_entropies(
                model, input_ids, attention_mask, logits_to_keep, *args, **kwargs
            )
        shard = self.replay.shard
        prefix, anchor_length = shard.jobs[batch["replay_index"]]
        inputs = {"input_ids": torch.tensor([prefix.input_ids], dtype=torch.long)}
        positions = torch.cat([_turn_positions(turn) for turn in prefix.turns])
        if len(prefix.turns) > 1:
            predictors, repeated = positions.unique(return_inverse=True)
        else:
            predictors, repeated = positions, None
        teacher_hidden = None
        if shard.frozen_replay is not None and not self.token_opd:
            stock = getattr(model.config, "architectures", None) == [STOCK_E4B_ARCHITECTURE]
            attention = (
                long_replay_attention(shard.frozen_replay.model, len(prefix.input_ids))
                if stock
                else nullcontext(False)
            )
            with self.teacher_lock, attention as unpadded:
                teacher_hidden = shard.frozen_replay(prefix.input_ids, positions, 0 if unpadded else anchor_length)
        hidden, _ = _student_hidden(model, inputs, predictors, prefix.loop_num_passes, self.chunk_tokens, shard.memory)
        if repeated is not None:
            # Backpropagate all actions that share a predictor to the backbone with FP32 accumulation.
            hidden = hidden.float().index_select(0, repeated.to(hidden.device)).to(hidden.dtype)
        actions = input_ids[0, -logits_to_keep:]
        logps, entropies = self.score(model, hidden, actions, teacher_hidden)
        if self.token_opd and not torch.isfinite(logps.detach()).all().item():
            turn = prefix.turns[0]
            raise FloatingPointError(
                f"Non-finite student OPD log-probabilities on {model.device} for "
                f"group {turn.group}, rollout {turn.index}, input length {len(prefix.input_ids)}."
            )
        ratio = (logps.detach() - batch["old_per_token_logps"][0]).exp()
        shard.counts += torch.stack(
            (
                ((ratio < 0.80) | (ratio > 1.28)).sum(),
                torch.isneginf(logps.detach()).sum(),
            )
        )
        return logps.unsqueeze(0), entropies.unsqueeze(0), None


def tiled_logprobs(model, hidden, actions, *, compute_entropy):
    head = model.get_output_embeddings()
    return chunked_head_logprobs(
        hidden,
        head.weight,
        actions,
        head.bias,
        1.0,
        softcap=model.config.get_text_config().final_logit_softcapping,
        compute_entropy=compute_entropy,
    )


def score_receipt(
    model, hidden, actions, teacher_hidden, *, teacher, strength, negative_scale, support_top_k, tiled_head
):
    if tiled_head:
        return tiled_logprobs(model, hidden, actions, compute_entropy=True)
    logits = project_logits(model, hidden).float()
    if teacher is not None:
        logits = guide_student_logits(
            logits,
            actions,
            teacher,
            teacher_hidden,
            strength=strength,
            negative_scale=negative_scale,
            support_top_k=support_top_k,
            guidance_direction="reverse-kl",
        )
    logps = selective_logprobs(logits[None], actions[None])[0]
    with torch.no_grad():
        entropy = logits.logsumexp(-1) - (logits.softmax(-1) * logits).sum(-1)
    return logps, entropy


def score_chunks(model, hidden, actions, teacher_hidden, *, scorer, chunk_tokens, tiled_head):
    if tiled_head:
        return scorer(model, hidden, actions, None)
    results = []
    score = partial(scorer, model)
    for start in range(0, len(actions), chunk_tokens):
        chunk = slice(start, start + chunk_tokens)
        results.append(
            checkpoint(
                score,
                hidden[chunk],
                actions[chunk],
                teacher_hidden[chunk] if teacher_hidden is not None else None,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        )
    return tuple(torch.cat(parts) for parts in zip(*results, strict=True))


def warm_tiled_head(model, *, teacher=False):
    """Compile the common tile shape before the replica threads enter Dynamo together."""
    head = model.get_output_embeddings()
    weight = head.weight.detach().requires_grad_(head.weight.requires_grad and not teacher)
    hidden = weight.new_zeros((128, weight.shape[1]), requires_grad=not teacher)
    actions = torch.arange(len(hidden), device=weight.device).remainder(weight.shape[0])
    logps, _ = chunked_head_logprobs(
        hidden,
        weight,
        actions,
        None if head.bias is None else head.bias.detach(),
        1.0,
        softcap=model.config.get_text_config().final_logit_softcapping,
        compute_entropy=not teacher,
    )
    if not teacher:
        logps.sum().backward()


def _replay_profile(prefix):
    length, depth = len(prefix.input_ids), prefix.loop_num_passes
    return length, depth, _replay_cost(length, depth, prefix.actions)


def opd_teacher_jobs(rows, student_config, *, prefix_reuse, student_workers):
    """Keep the same predictor positions and frozen cache anchors as the inline teacher."""
    prefixes = replay_prefixes(rows, reuse=prefix_reuse in ("all", "nested") and can_reuse_prefixes(student_config))
    partitions = partition_replay(
        prefixes, min(student_workers, len(prefixes)), distribute_offloaded=True, profile=_replay_profile
    )
    reuse = prefix_reuse in ("all", "frozen")
    return prefixes, [job for partition in partitions for job in _frozen_jobs(partition, reuse=reuse)]


@torch.no_grad()
def score_opd_teacher_shard(teacher, jobs):
    """Retain only the full-distribution log-probability of each sampled token."""
    replay = FrozenPrefixReplay(teacher)
    device = replay.device
    started = monotonic()
    scores = {}
    uncached_retries = 0
    unpadded_prefixes = 0
    with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
        for i, (prefix, anchor) in enumerate(jobs):
            if i and i % 64 == 0:
                print(f"OPD teacher {device}: {i}/{len(jobs)} prefixes complete", flush=True)  # noqa: T201
            positions = torch.cat([_turn_positions(turn) for turn in prefix.turns])
            actions = torch.cat([torch.tensor(turn.token_ids) for turn in prefix.turns]).to(device)
            with long_replay_attention(teacher, len(prefix.input_ids)) as unpadded:
                if unpadded:
                    unpadded_prefixes += 1
                    anchor = 0
                for score_anchor in (anchor, 0) if anchor else (0,):
                    hidden = replay(prefix.input_ids, positions, score_anchor)
                    logps, _ = tiled_logprobs(teacher, hidden, actions, compute_entropy=False)
                    logps = logps.cpu()
                    if torch.isfinite(logps).all():
                        scores[id(prefix)] = logps
                        break
                    if score_anchor:
                        uncached_retries += 1
                        logger.warning(
                            "Retrying non-finite OPD teacher scores without a frozen prefix cache on %s", device
                        )
                else:
                    turn = prefix.turns[0]
                    raise FloatingPointError(
                        f"Non-finite teacher OPD log-probabilities on {device} for "
                        f"group {turn.group}, rollout {turn.index}, input length {len(prefix.input_ids)}."
                    )
    return scores, {
        "device": str(device),
        "prefixes": len(jobs),
        "seconds": monotonic() - started,
        "forwards": replay.forward_calls,
        "input_tokens": replay.input_tokens,
        "cache_hits": replay.cache_hits,
        "uncached_retries": uncached_retries,
        "unpadded_prefixes": unpadded_prefixes,
    }


def score_opd_teacher(teacher_path, prefixes, jobs, devices):
    """Score disjoint frozen-prefix groups on teacher replicas before loading the students."""
    started = monotonic()
    groups = {}
    for i, (prefix, anchor) in enumerate(jobs):
        key = prefix.input_ids[:anchor].tobytes() if anchor else i
        groups.setdefault(key, []).append((prefix, anchor))
    devices = devices[: len(groups)]
    if torch.cuda.get_device_capability(devices[0])[0] == 9:
        # Inline E4B replay installs this process-wide patch when it loads the student first.
        patch_sdpa_for_wide_heads()
    partitions = [[] for _ in devices]
    loads = [0.0] * len(devices)
    weighted = [(sum(_replay_profile(prefix)[2] for prefix, _ in group), group) for group in groups.values()]
    for weight, group in sorted(weighted, key=lambda entry: entry[0], reverse=True):
        index = min(range(len(loads)), key=loads.__getitem__)
        partitions[index].extend(group)
        loads[index] += weight

    teachers = []
    for device in devices:
        with torch.cuda.device(device):
            torch.cuda.reset_peak_memory_stats(device)
            teacher = load_gemma(teacher_path, device, frozen=True)
            warm_tiled_head(teacher, teacher=True)
            teachers.append(teacher)
    load_seconds = monotonic() - started
    with torch.compiler.set_stance("eager_on_recompile"), ThreadPoolExecutor(len(devices)) as pool:
        results = list(pool.map(score_opd_teacher_shard, teachers, partitions))
    shards = [metrics for _, metrics in results]
    scores = {key: logps for shard, _ in results for key, logps in shard.items()}
    if len(scores) != len(prefixes):
        raise RuntimeError("OPD teacher did not score every replay prefix.")
    metrics = {
        "teacher_replay_shards": shards,
        "teacher_forwards": sum(s["forwards"] for s in shards),
        "teacher_input_tokens": sum(s["input_tokens"] for s in shards),
        "teacher_prefix_cache_hits": sum(s["cache_hits"] for s in shards),
        "teacher_uncached_score_retries": sum(s["uncached_retries"] for s in shards),
        "teacher_unpadded_prefixes": sum(s["unpadded_prefixes"] for s in shards),
        "teacher_load_seconds": load_seconds,
        "teacher_scoring_seconds": monotonic() - started - load_seconds,
        "teacher_peak_allocated_gib": {
            str(device): torch.cuda.max_memory_allocated(device) / 2**30 for device in devices
        },
    }
    return OPDTeacherScores(prefixes, scores, metrics)


def train_receipt_round(
    student,
    teacher,
    optimizer,
    rows,
    *,
    strength,
    negative_scale,
    support_top_k,
    prefix_reuse,
    chunk_tokens,
    output_dir: Path,
    processing_class,
    tiled_head=False,
    replicas=(),
    replay_offload="host",
    token_opd=False,
    opd_scores=None,
    replay_exchange=None,
    auxiliary_width=None,
    auxiliary_assignment=None,
):
    """Run one Halo step with the original receipt denominator, schedule and optimizer state."""
    if any(row.temperature != 1.0 or row.top_k > 0 or row.top_p != 1.0 for row in rows):
        raise ValueError("This Halo replay path requires full-vocabulary temperature-one rollouts.")
    total = sum(len(row.token_ids) for row in rows)
    active = rows if token_opd else [row for row in rows if row.advantage]
    if not active:
        return {"updated": False, "tokens": 0}
    if (not token_opd and opd_scores is not None) or (teacher is not None and opd_scores is not None):
        raise ValueError("Precomputed OPD scores replace the inline teacher in sampled-token OPD.")
    if token_opd and ((teacher is None and opd_scores is None) or strength != 0.0 or negative_scale != 0.0):
        raise ValueError("Sampled-token OPD requires frozen teacher scores and zero OPRD coefficients.")
    if not token_opd and (teacher is None) != (strength == 0.0 and negative_scale == 0.0):
        raise ValueError("OPRD requires its frozen teacher exactly when guidance is active.")
    if tiled_head and teacher is not None and not token_opd:
        raise ValueError("The tiled head scores known actions and cannot discover the OPRD top-k support.")

    prefixes = (
        opd_scores.prefixes
        if opd_scores is not None
        else replay_prefixes(active, reuse=prefix_reuse in ("all", "nested") and can_reuse_prefixes(student))
    )
    models = (student, *replicas)[: len(prefixes)]
    reuse_frozen = teacher is not None and prefix_reuse in ("all", "frozen") and student.device.type == "cuda"

    width = len(models) if auxiliary_width is None else auxiliary_width
    if auxiliary_width is not None and (
        len(models) != (width if auxiliary_assignment else 1) or not 2 <= width <= len(prefixes) or token_opd
    ):
        raise ValueError("Unexpected auxiliary replica count or replay partition")

    def partition(count):
        return partition_replay(prefixes, count, distribute_offloaded=True, profile=_replay_profile)

    def shard(model, jobs, index):
        return ReplayShard(
            model,
            jobs,
            FrozenPrefixReplay(teacher) if teacher is not None else None,
            ReplayMemory(adaptive=index > 0 and replay_offload == "adaptive"),
            torch.zeros(2, dtype=torch.int64, device=model.device),
            opd_advantage_sum=torch.zeros((), device=model.device) if token_opd else None,
        )

    def build(parts, first=0):
        return [
            shard(model, _frozen_jobs(part, reuse=reuse_frozen), i)
            for i, (model, part) in enumerate(zip(models, parts, strict=True), start=first)
        ]

    balance = auxiliary_assignment or (replay_exchange.mode if replay_exchange else None)
    if balance in ("calibrate", "balanced") and (
        len(prefixes) < width * 2 or (replay_exchange and replay_exchange.offer["width"] != width)
    ):
        if auxiliary_assignment:
            raise ValueError("Too few prefixes for two hosts")
        replay_exchange = balance = None
    if balance in ("calibrate", "balanced"):
        parts = partition(width * 2)
        if auxiliary_assignment:
            waves = [build(parts[width:], first=width)]
            if balance == "calibrate":
                waves.insert(0, build(parts[:width]))
            shards = waves[0]
        else:
            shards = build(partition(width) if balance == "calibrate" else parts[:width])
            remote_parts = parts if balance == "calibrate" else parts[width:]
            jobs = [job for part in remote_parts for job in _frozen_jobs(part, reuse=reuse_frozen)]
            remote = shard(models[-1], jobs, width)
    else:
        first = 0 if auxiliary_width is None else width - 1
        shards = build(partition(width)[first:], first)
    # TRL requires a batch of at least num_generations. The eight entries describe one completed rollout round.
    dataset = Dataset.from_dict({"prompt": [""] * 8})
    args = ReceiptGRPOConfig(
        output_dir=str(output_dir),
        max_steps=1,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=1,
        steps_per_generation=1,
        num_generations=8,
        beta=0.0,
        scale_rewards="none",
        loss_type="dapo",
        epsilon=0.20,
        epsilon_high=0.28,
        importance_sampling_level="token",
        use_vllm=False,
        vllm_importance_sampling_correction=False,
        max_grad_norm=1.0,
        activation_checkpointing=False,
        bf16=False,
        fp16=False,
        use_cpu=student.device.type == "cpu",
        learning_rate=optimizer.param_groups[0]["lr"],
        remove_unused_columns=False,
        save_strategy="no",
        logging_strategy="steps",
        logging_steps=1,
        report_to="none",
        disable_tqdm=True,
        shuffle_dataset=False,
        seed=42,
    )
    for group in optimizer.param_groups:
        group["initial_lr"] = group["lr"]
    scheduler = LambdaLR(optimizer, lambda _: 1.0)
    scorer = partial(
        score_receipt,
        teacher=None if token_opd else teacher,
        strength=strength,
        negative_scale=negative_scale,
        support_top_k=support_top_k,
        tiled_head=tiled_head,
    )
    trainer = ReceiptGRPOTrainer(
        model=student,
        args=args,
        processing_class=processing_class,
        environment_cls=ReceiptEnvironment,
        parallelism_config=ParallelismConfig(),
        train_dataset=dataset,
        optimizers=(optimizer, scheduler),
        shards=shards,
        action_count=total,
        score=partial(score_chunks, scorer=scorer, chunk_tokens=chunk_tokens, tiled_head=tiled_head),
        chunk_tokens=chunk_tokens,
        token_opd=token_opd,
        opd_scores=opd_scores,
        async_config=AsyncRolloutConfig(enable_prefetch=False, use_chunked_grpo_logprobs=True),
    )
    if auxiliary_width is not None:
        # No trainer.train(), clipping, optimizer, scheduler or checkpoint step on the auxiliary host.
        trainer.current_gradient_accumulation_steps = 1
        if auxiliary_assignment:
            from competition.gemma12b.mixed_rl.replay_balance import auxiliary  # noqa: PLC0415

            return auxiliary(trainer, waves)
        student.zero_grad(set_to_none=True)
        return shards[0], trainer._run_shard(shards[0]), total
    if balance in ("calibrate", "balanced"):
        trainer.remote_shard = remote
        trainer.local_fallback = lambda: build(partition(width))
    trainer.replay_exchange = replay_exchange
    if (tiled_head or token_opd) and len(shards) > 1 and student.device.type == "cuda":
        if tiled_head:
            for shard in shards:
                with torch.cuda.device(shard.model.device):
                    warm_tiled_head(shard.model)
        if token_opd and teacher is not None:
            with torch.cuda.device(teacher.device):
                warm_tiled_head(teacher, teacher=True)
        # Dynamo's FX tracing state is shared by threads. Cached tiles stay compiled, while new shapes use eager tiles.
        with torch.compiler.set_stance("eager_on_recompile"):
            result = trainer.train()
    else:
        result = trainer.train()
    shards = trainer.shards
    clipped, unsupported = sum(shard.counts.to(student.device) for shard in shards).tolist()
    norm = next((entry["grad_norm"] for entry in reversed(trainer.state.log_history) if "grad_norm" in entry), None)
    if (
        result.global_step != 1
        or trainer.accelerator.optimizer_step_was_skipped
        or norm is None
        or not math.isfinite(norm)
        or not math.isfinite(result.training_loss)
    ):
        raise RuntimeError("Halo did not apply the receipt's one optimizer step.")
    report = {
        "updated": True,
        "tokens": total,
        "loss": result.training_loss,
        "grad_norm": norm,
        "clip_fraction": clipped / total,
        "outside_sampling_support": unsupported,
        "student_forwards": len(prefixes),
        "replay_sampled_calls": len(active),
        "student_input_tokens": sum(len(prefix.input_ids) for prefix in prefixes),
        "trainer": "halo-environmental-grpo",
        "head_scoring": "tiled" if tiled_head else "legacy-logits",
        "student_replay_shards": [
            {
                "device": "auxiliary" if shard is getattr(trainer, "remote_shard", None) else str(shard.model.device),
                "prefixes": len(shard.jobs),
                "seconds": shard.elapsed,
            }
            for shard in shards
        ],
        "long_gpu_resident_calls": sum(shard.memory.resident for shard in shards),
        "long_host_offload_calls": sum(shard.memory.offloaded for shard in shards),
        "resident_forward_oom_retries": sum(shard.memory.forward_ooms for shard in shards),
        "resident_shard_oom_retries": sum(shard.memory.shard_ooms for shard in shards),
        "grpo_config": {
            "loss_type": args.loss_type,
            "beta": args.beta,
            "scale_rewards": args.scale_rewards,
            "epsilon": args.epsilon,
            "epsilon_high": args.epsilon_high,
        },
    }
    if replay_exchange is not None:
        report["shared_replay"] = replay_exchange.report
    if teacher is not None:
        report.update(
            teacher_forwards=sum(shard.frozen_replay.forward_calls for shard in shards),
            teacher_input_tokens=sum(shard.frozen_replay.input_tokens for shard in shards),
            teacher_prefix_cache_hits=sum(shard.frozen_replay.cache_hits for shard in shards),
        )
    if opd_scores is not None:
        report.update(opd_scores.metrics)
    if token_opd:
        reverse_kl = -sum(shard.opd_advantage_sum.item() for shard in shards) / total
        if not math.isfinite(reverse_kl):
            raise RuntimeError("Sampled-token OPD produced nonfinite teacher log-probabilities.")
        report.update(advantage_source="sampled-token-opd", sampled_reverse_kl=reverse_kl)
    return report
