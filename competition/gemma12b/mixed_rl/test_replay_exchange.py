"""Bytewise parity of a real Halo update and the filesystem path on small CPU models."""

import json
from array import array
from copy import deepcopy
from threading import Event
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast

from competition.gemma12b.mixed_rl import replay_balance, replay_worker
from competition.gemma12b.mixed_rl import replay_exchange as exchange
from competition.gemma12b.mixed_rl.halo_round import train_receipt_round
from competition.gemma12b.mixed_rl.oprd_replay import ReplayTurn
from competition.gemma12b.mixed_rl.oprd_update import load_optimizer
from competition.gemma12b.mixed_rl.test_oprd_update import make_student


def _bytes(tensor):
    return tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)


def _compare(first, second):
    if isinstance(first, torch.Tensor):
        assert first.dtype == second.dtype and first.shape == second.shape
        assert torch.equal(_bytes(first), _bytes(second))
    elif isinstance(first, dict):
        assert first.keys() == second.keys()
        for k, v in first.items():
            _compare(v, second[k])
    elif isinstance(first, (list, tuple)):
        for a, b in zip(first, second, strict=True):
            _compare(a, b)
    else:
        assert first == second


@pytest.mark.parametrize("guided", [True, False])
def test_exact_optimizer_and_gradient(tmp_path, guided):
    torch.manual_seed(173)
    template = make_student().bfloat16()
    teacher = make_student().bfloat16().eval().requires_grad_(False) if guided else None
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({str(i): i for i in range(32)}, unk_token="1")),
        pad_token="0",
        eos_token="1",
    )
    rows = [
        ReplayTurn(
            "app",
            "group",
            i,
            1 + i % 2,
            (0.0, -0.5, 0.5, -0.5)[i % 4],
            array("I", [2, i + 3]),
            array("I", [3, 8, 5]),
            array("f", [-3.6, -3.5, -3.7]),
            -1,
            1.0,
            1.0,
        )
        for i in range(12)
    ]
    width = 3 if guided else 4
    kwargs = {
        "strength": 0.38 if guided else 0.0,
        "negative_scale": 0.0,
        "support_top_k": 7,
        "prefix_reuse": "all",
        "chunk_tokens": 2,
        "output_dir": tmp_path,
        "processing_class": tokenizer,
        "replay_offload": "adaptive",
    }

    def run(peer=None):
        model = deepcopy(template)
        optimizer = load_optimizer(model, lr=0.002, weight_decay=0.01)
        grads = {}
        optimizer.register_step_pre_hook(
            lambda *_: grads.update({k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None})
        )
        report = train_receipt_round(
            model,
            teacher,
            optimizer,
            rows,
            replicas=tuple(deepcopy(model) for _ in range(width - 1)),
            replay_exchange=peer,
            **kwargs,
        )
        assert grads and report["tokens"] == 36
        return (
            model.state_dict(),
            optimizer.state_dict(),
            grads,
            {k: report[k] for k in ("loss", "grad_norm", "clip_fraction", "student_forwards", "tokens")},
        )

    baseline = run()
    other = deepcopy(template)
    aux_optimizer = load_optimizer(other, lr=0.002, weight_decay=0.01)
    shard, loss, total = train_receipt_round(other, teacher, aux_optimizer, rows, auxiliary_width=width, **kwargs)
    _compare(template.state_dict(), other.state_dict())
    assert not aux_optimizer.state
    offer = {"width": width, "ticket": "a" * 32, "timeout": 1}
    for mode in ("verify", "offload", "corrupt", "wrong_layout", "different"):
        peer = exchange.Exchange(tmp_path, offer.copy(), "offload" if mode in ("corrupt", "wrong_layout") else mode)
        if mode == "wrong_layout":
            peer.offer["layout"] = "0" * 64
        if mode == "different":
            peer.mode = "verify"
            grad = next(p.grad for p in other.parameters() if p.grad is not None)
            grad.flatten()[0] += 1
        peer.work.mkdir(parents=True, exist_ok=True)
        exchange.export_shard(peer.work, offer["ticket"], shard, loss, total)
        if mode == "corrupt":
            (peer.work / "gradient.safetensors").write_bytes(b"truncated")
        _compare(baseline, run(peer))
        assert peer.report["status"] == {"verify": "verified", "offload": "offloaded"}.get(mode, "local_fallback")
        if mode == "verify":
            offer["layout"] = peer.report["layout"]
        if mode == "wrong_layout":
            assert "layout" in peer.report["reason"]
        if mode == "different":
            assert peer.report["differences"] == 1
        assert not (peer.work / "gradient.safetensors").exists()

    def auxiliary(assignment):
        student = deepcopy(template)
        dummy = torch.optim.SGD(student.parameters(), lr=0)
        return train_receipt_round(
            student,
            teacher,
            dummy,
            rows,
            auxiliary_width=width,
            auxiliary_assignment=assignment,
            replicas=tuple(deepcopy(student) for _ in range(width - 1)),
            **kwargs,
        )

    full, value, total = auxiliary("calibrate")
    assert total == 36 and len(full.wave_seconds) == 2
    assert sum(p.actions for p, _ in full.jobs) == sum(len(r.token_ids) for r in rows if r.advantage)
    audit = exchange.Exchange(tmp_path, {"width": width, "ticket": "b" * 32, "timeout": 1}, "calibrate")
    audit.work.mkdir()
    exchange.export_shard(audit.work, audit.offer["ticket"], full, value, total)
    _compare(baseline, run(audit))
    assert audit.report["status"] in ("calibrated", "rejected"), audit.report
    assert audit.report["cosine"] > 0.99 and audit.report["counts_match"]

    half, value, total = auxiliary("balanced")
    assert len(half.wave_seconds) == 1 and 0 < sum(p.actions for p, _ in half.jobs) < total
    for broken in (True, False):
        split = exchange.Exchange(tmp_path, dict(audit.offer), "balanced")
        exchange.export_shard(split.work, split.offer["ticket"], half, value, total)
        if broken:
            (split.work / "gradient.safetensors").write_bytes(b"partial")
        state = run(split)
        if broken:
            assert split.report["status"] == "local_fallback"
            _compare(baseline, state)
        else:
            assert split.report["status"] == "balanced", split.report
            # Compare the fused two-host update against the full doubled partition on a single machine.
            opt = load_optimizer(full.model, lr=0.002, weight_decay=0.01)
            scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
            torch.nn.utils.clip_grad_norm_(full.model.parameters(), 1.0)
            _compare({k: p.grad for k, p in full.model.named_parameters() if p.grad is not None}, state[2])
            opt.step()
            scheduler.step()
            _compare(full.model.state_dict(), state[0])
            _compare(opt.state_dict(), state[1])
        assert not (split.work / "gradient.safetensors").exists()


def test_balanced_placement_requires_accuracy_and_speed():
    stats = {
        "cosine": 0.9998,
        "relative_l2": 0.02,
        "norm_ratio": 1.001,
        "loss_matches": True,
        "counts_match": True,
        "local_seconds": 800,
        "expected_seconds": 470,
    }
    assert replay_balance.accepted(stats)
    for k, v in {
        "cosine": 0.998,
        "relative_l2": 0.08,
        "norm_ratio": 0.95,
        "loss_matches": False,
        "counts_match": False,
        "expected_seconds": 790,
    }.items():
        assert not replay_balance.accepted({**stats, k: v})


def test_recover_only_owned_files_and_absent_peer(tmp_path):
    args = SimpleNamespace(round=tmp_path / "rounds/round-2/round.json", shared_replay="verify")
    root = tmp_path / ".shared-replay/jobs"
    orphan = root / ("a" * 32)
    orphan.mkdir(parents=True)
    (orphan / "owner").write_text(orphan.name)
    (orphan / "gradient.part").touch()
    foreign = root / ("b" * 32)
    foreign.mkdir()
    with exchange.exchange(args, {}, 3) as peer:
        assert peer is None
    assert not orphan.exists() and foreign.exists()


def test_no_gradient_when_disk_reserve_would_be_exceeded(monkeypatch, tmp_path):
    model = torch.nn.Linear(5, 2)
    model(torch.ones(5)).sum().backward()
    monkeypatch.setattr(exchange.shutil, "disk_usage", lambda _: SimpleNamespace(free=exchange.RESERVE))
    with pytest.raises(OSError, match="insufficient space"):
        exchange.export_shard(tmp_path, "ticket", SimpleNamespace(model=model), None, 0)
    assert not list(tmp_path.iterdir())


def test_ticket_mismatch_timeout_and_late_writer(tmp_path):
    peer = exchange.Exchange(tmp_path, {"ticket": "current", "timeout": 1}, "offload")
    peer.work.mkdir(parents=True)
    exchange.publish(tmp_path / "worker.json", {"state": "running", "ticket": "old"})
    with pytest.raises(RuntimeError, match="Lost replay"):
        peer.wait(1)
    exchange.publish(tmp_path / "worker.json", {"state": "running", "ticket": "current"})
    with pytest.raises(TimeoutError):
        peer.wait(0)
    exchange.publish(peer.work / "done.json", {"ticket": "old"})
    with pytest.raises(ValueError, match="Stale"):
        peer.consume(None, 1, None)
    (peer.work / "done.json").unlink()
    peer.work.rmdir()
    with pytest.raises(FileNotFoundError):
        exchange.publish(peer.work / "done.json", {})
    assert not peer.work.exists()


def test_only_verified_layout_can_delegate(tmp_path, monkeypatch):
    request = tmp_path / "rounds/round-0/round.json"
    request.parent.mkdir(parents=True)
    d = tmp_path / ".shared-replay"
    d.mkdir()
    exchange.publish(d / "worker.json", {"worker": "test", "state": "ready"})
    args = SimpleNamespace(round=request, shared_replay="offload")
    plan = {"width": 3, "teacher": "teacher", "compatibility": "a", "owner": "unit", "options": {}}
    monkeypatch.setattr(exchange, "make_plan", lambda *_: plan)
    manifest = {"step": 0, "policy": "digest"}
    with exchange.exchange(args, manifest, 3) as peer:
        assert peer.mode == "verify"
        peer.report.update(status="verified", layout="0" * 64)
    assert not (d / "active.json").exists() and not list((d / "jobs").iterdir())
    with exchange.exchange(args, manifest, 3) as peer:
        assert peer.mode == "offload"
    proof = next(d.glob("verified-*.json"))
    proof.write_bytes(b"{")
    with exchange.exchange(args, manifest, 3) as peer:
        assert peer.mode == "verify"
        peer.report.update(status="verified", layout="0" * 64)
    exchange.publish(d / "worker.json", {"worker": "replacement", "state": "ready"})
    with exchange.exchange(args, manifest, 3) as peer:
        assert peer.mode == "verify"
        peer.report.update(status="verified", layout="0" * 64)
    plan["compatibility"] = "b"
    with pytest.raises(RuntimeError, match="update failed"), exchange.exchange(args, manifest, 3) as peer:
        assert peer.mode == "verify"
        peer.report.update(status="verified", layout="0" * 64)
        raise RuntimeError("update failed")
    with exchange.exchange(args, manifest, 3) as peer:
        assert peer.mode == "verify"
    assert json.loads((request.parent / "shared-replay.json").read_text())["mode"] == "verify"


def test_one_balanced_audit_per_session_across_annealing(tmp_path, monkeypatch):
    request = tmp_path / "rounds/round-0/round.json"
    request.parent.mkdir(parents=True)
    d = tmp_path / ".shared-replay"
    d.mkdir()
    exchange.publish(d / "worker.json", {"worker": "first", "state": "ready"})
    args = SimpleNamespace(round=request, shared_replay="balanced", teacher=tmp_path / "teacher")
    plan = {
        "width": 3,
        "teacher": "teacher",
        "compatibility": {"gpu": "B200", "guided": True},
        "owner": "unit",
        "options": {"strength": 0.5},
    }
    monkeypatch.setattr(exchange, "make_plan", lambda *_: plan.copy())
    manifest = {"step": 0, "policy": "digest"}
    with exchange.exchange(args, manifest, 3) as peer:
        assert peer.mode == peer.offer["assignment"] == "calibrate"
        peer.report.update(status="calibrated", layout="b" * 64)
    plan.update(width=4, teacher=None, compatibility={"gpu": "B200", "guided": False}, options={"strength": 0.0})
    with exchange.exchange(args, manifest, 4) as peer:
        assert peer.mode == peer.offer["assignment"] == "balanced"
        assert peer.offer["layout"] == "b" * 64
        peer.report.update(status="local_fallback")
    with exchange.exchange(args, manifest, 4) as peer:
        assert peer is None
    exchange.publish(d / "worker.json", {"worker": "replacement", "state": "ready"})
    with exchange.exchange(args, manifest, 4) as peer:
        assert peer.mode == "calibrate"
        peer.report["status"] = "rejected"
    with exchange.exchange(args, manifest, 4) as peer:
        assert peer is None


def test_once_worker_waits_for_reader_and_removes_orphan(tmp_path, monkeypatch):
    root = tmp_path / ".shared-replay"
    ticket = "d" * 32
    work = root / "jobs" / ticket
    work.mkdir(parents=True)
    (work / "owner").write_text(ticket)
    payload = work / "gradient.safetensors"
    active = root / "active.json"
    monkeypatch.setattr(replay_worker, "uuid4", lambda: SimpleNamespace(hex="mock"))
    exchange.publish(active, {"worker": "mock", "ticket": ticket, "round": 1})
    monkeypatch.setattr(replay_worker, "serve", lambda *_: payload.touch())
    stop = Event()

    def expire(_):
        assert payload.exists()
        active.unlink()
        return False

    monkeypatch.setattr(stop, "wait", expire)
    replay_worker.watch(tmp_path, stop, once=True)
    assert not payload.exists()
    assert not (root / "worker.json").exists()
