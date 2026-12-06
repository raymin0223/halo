"""Paired pass@1 over complete task episodes at one fixed recurrent depth."""

import copy
import hashlib
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from competition.gemma12b import oprd_quick_eval as quick


@pytest.fixture
def scores(monkeypatch):
    panel = {domain: [{"id": "a"}, {"id": "b"}] for domain in quick.DOMAINS}
    monkeypatch.setattr(quick, "panel", lambda: panel)
    return {domain: {"a": 0, "b": 1} for domain in panel}


def test_paired_pass_at_one(scores):
    after = copy.deepcopy(scores)
    after["app"]["a"] = 1
    result = quick.comparison(scores, after)
    assert result["app"]["trials_per_checkpoint"] == 2
    assert result["app"]["per_task_pass_at_1"]["a"] == {"step0": 0, "step20": 1, "delta": 1}
    assert result["app"]["pass_at_1"] == {"step0": 0.5, "step20": 1.0, "delta": 0.5}
    assert result["support"]["pass_at_1"]["delta"] == 0


def test_incomplete_trial_is_never_averaged(scores):
    incomplete = copy.deepcopy(scores)
    incomplete["research"].pop("a")
    with pytest.raises(ValueError, match="incomplete"):
        quick.comparison(scores, incomplete)


def test_half_sample_is_fixed_across_input_order():
    rows = [{"id": f"task-{i}"} for i in range(30)]
    chosen = quick.half_sample(rows)
    assert len({row["id"] for row in chosen}) == 15
    assert chosen == quick.half_sample(list(reversed(rows)))
    assert chosen != rows[:15]


def test_half_panel_serves_only_the_candidate_and_frozen_customer(tmp_path, monkeypatch):
    candidate = tmp_path / "update-20"
    candidate.mkdir()
    (candidate / "model.safetensors").touch()
    out = tmp_path / "report"
    customer = tmp_path / "frozen-customer"
    agent_rows = {"support": [{"id": "s0", "domain": "airline"}, {"id": "s1", "domain": "retail"}]}
    agent_rows.update({key: [{"id": key}] for key in ("research", "app")})
    knowledge_rows = {key: [{"id": key}] for key in ("aime", "mmlu")}
    bench_scores = {key: {row["id"]: 1 for row in rows} for key, rows in (agent_rows | knowledge_rows).items()}
    knowledge = (knowledge_rows, {}, {"panel": "half"})
    starts = []

    def save(path, payload):
        path.write_text(json.dumps(payload))

    def weights(path):
        return {candidate: "trained-weights", customer: "customer-weights"}[path]

    @contextmanager
    def server(checkpoint, *_args, **_kwargs):
        assert checkpoint == customer
        yield

    def run_depth(checkpoint, weights, depth, output, *, knowledge, half_panel):
        assert checkpoint == candidate and weights == "trained-weights" and half_panel
        assert knowledge[0] == knowledge_rows
        assert output == out / "candidate" / f"p{depth}"
        starts.append(depth)
        return bench_scores

    (tmp_path / "original-extended.json").write_text('{"protocol":{}}')
    monkeypatch.setitem(
        sys.modules, "agent_eval", SimpleNamespace(USER_PORT=1234, python_for=lambda _: "py", server=server)
    )
    monkeypatch.setitem(sys.modules, "evaluate", SimpleNamespace(save=save, weights_digest=weights))
    monkeypatch.setitem(sys.modules, "fetch", SimpleNamespace(directory=lambda _: customer))
    monkeypatch.setitem(
        sys.modules,
        "run_selected_evals",
        SimpleNamespace(
            BASE="original",
            BASE_DOMAINS=dict.fromkeys(quick.DOMAINS, tmp_path),
            BASE_WEIGHTS="customer-weights",
            RUNS=tmp_path,
            sha=lambda _: "hash",
        ),
    )
    monkeypatch.setattr(quick, "panel", lambda **_: agent_rows)
    monkeypatch.setattr(quick, "knowledge_panel", lambda _, size: knowledge if size == "half" else pytest.fail(size))
    monkeypatch.setattr(quick, "model_layout", lambda _: ("e4b", "split_qkv", 131072, 42, 18))
    monkeypatch.setattr(quick, "run_depth", run_depth)
    monkeypatch.setenv("HALO_OPRD_ROLLOUT", "1")
    monkeypatch.setattr(sys, "argv", ["eval", "--checkpoint", str(candidate), "--output", str(out), "--half-panel"])

    quick.main()
    quick.main()
    assert sorted(starts) == [1, 2, 3]
    plan = quick.read(out / "plan.json")
    assert plan["panel"] == "half"
    assert plan["checkpoints"] == {"candidate": str(candidate)}
    assert plan["scored_episodes"] == 18
    summary = quick.read(out / "summary.json")
    assert set(summary["scores"]) == {"candidate"}
    assert summary["by_depth"]["p3"]["support"]["macro_success_at_1"] == 1


def test_pass_at_one_resumes_one_native_worker_per_domain(tmp_path, monkeypatch, scores):
    checkpoint = tmp_path / "checkpoint"
    folder = tmp_path / "p2"
    calls = []

    def save(path, payload):
        path.write_text(json.dumps(payload))

    @contextmanager
    def server(_checkpoint, _alias, _port, _gpu, log, **options):
        log.write_text("Looped Gemma: 2 passes, 42 physical layers, 36 independent KV slots.")
        yield "http://localhost/v1"

    def model_identity(url, alias):
        return {"id": alias, "root": str(checkpoint), "max_model_len": 131072}

    def run_worker(command, **options):
        key = command[command.index("--worker") + 1]
        seed = int(command[command.index("--seed") + 1])
        out = Path(command[command.index("--output") + 1])
        calls.append((key, seed))
        assert out == folder / "seed-42" / key
        save(out / ("pilot-scores.json" if key == "app" else "scores.json"), {"scores": scores[key]})

    monkeypatch.setitem(
        sys.modules,
        "agent_eval",
        SimpleNamespace(AGENTS=tmp_path, USER_PORT=1234, python_for=lambda _: sys.executable, server=server),
    )
    monkeypatch.setitem(sys.modules, "agents", SimpleNamespace(support=SimpleNamespace(model_identity=model_identity)))
    monkeypatch.setitem(sys.modules, "evaluate", SimpleNamespace(save=save))
    monkeypatch.setattr(quick, "model_layout", lambda _: ("e4b", "split_qkv", 131072, 42, 18))
    monkeypatch.setattr(quick.subprocess, "run", run_worker)

    assert quick.run_depth(checkpoint, "weights", 2, folder) == scores
    assert quick.run_depth(checkpoint, "weights", 2, folder) == scores
    assert sorted(calls) == sorted((domain, 42) for domain in quick.DOMAINS)
    assert quick.read(folder / "scores.json") == {"metric": "pass@1", "seed": 42, "scores": scores}


def test_pass_at_one_cannot_mix_with_four_trial_artifacts(tmp_path, scores):
    plan = {"metric": "pass@1", "seed": 42}
    manifest = tmp_path / "plan.json"
    assert quick.check_output_plan(tmp_path, plan) == manifest
    (tmp_path / "step0").mkdir()
    with pytest.raises(ValueError, match="require their original plan"):
        quick.check_output_plan(tmp_path, plan)
    manifest.write_text(json.dumps({"trial_seeds": [42, 43, 44, 45]}))
    with pytest.raises(ValueError, match="different experiment"):
        quick.check_output_plan(tmp_path, plan)
    manifest.write_text(json.dumps(plan))
    assert quick.check_output_plan(tmp_path, plan) == manifest

    depth_scores = tmp_path / "scores.json"
    depth_scores.write_text(json.dumps({str(seed): scores for seed in [42, 43, 44, 45]}))
    with pytest.raises(ValueError, match="scores for seed 42"):
        quick.read_depth_scores(depth_scores)


def test_knowledge_panel_matches_frozen_development_inputs(tmp_path, monkeypatch):
    rows = [{"id": key, "source": key, "quick": True} for key in ("aime", "mmlu", "screenspot")]
    rows.append({"id": "aime-extra", "source": "aime", "quick": False})
    refs = [{"id": row["id"], "answer": "answer"} for row in rows]
    path = tmp_path / "references.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in refs))

    def digest(text):
        return hashlib.sha256(text.encode()).hexdigest()

    protocol = {
        **quick.SAMPLING,
        "seed": 42,
        "seed_policy": "item seed",
        "mmlu_pro_extraction": True,
        "questions": digest(json.dumps(rows)),
        "references": hashlib.sha256(path.read_bytes()).hexdigest(),
        "budgets": {"aime": 32768, "mmlu": 32768},
    }
    monkeypatch.setitem(sys.modules, "evaluate", SimpleNamespace(BUDGET=protocol["budgets"], selected=lambda _: rows))
    monkeypatch.setitem(
        sys.modules,
        "panel",
        SimpleNamespace(OUT=tmp_path, SEED=42, digest=digest, lines=json.dumps, read_lines=lambda _: refs),
    )
    monkeypatch.setattr(
        quick, "KNOWLEDGE_COUNTS", {"quick": {"aime": 1, "mmlu": 1}, "extended": {"aime": 2, "mmlu": 1}}
    )
    selected, references, manifest = quick.knowledge_panel(protocol, "quick")
    assert set(selected) == set(references) == {"aime", "mmlu"}
    assert manifest["panel"] == "quick"
    assert "aime-extra" in quick.knowledge_panel(protocol, "extended")[1]
    path.write_text("changed")
    with pytest.raises(ValueError, match="questions or references differ"):
        quick.knowledge_panel(protocol, "quick")


def test_standalone_requests_resume_and_keep_regular_grading(tmp_path, monkeypatch):
    rows = {key: [{"source": key, "id": f"{key}-0", "prompt": f"Public {key}"}] for key in ("aime", "mmlu")}
    refs = {"aime-0": "314", "mmlu-0": "C"}
    knowledge = (rows, refs, {"references_sha256": "pinned"})
    identity = {"depth": 2, "weights_sha256": "original"}
    calls = []

    def post_item(url, model, row, budget):
        assert url == "http://localhost/v1" and model == "checkpoint-p2"
        assert row == rows[row["source"]][0] and budget == 32768
        key = row["id"]
        calls.append(key)
        return {"id": key, "answer": refs[key], "finish_reason": "length"}

    def correct(source, answer, reference, *, mmlu_pro_extraction):
        assert source in rows and mmlu_pro_extraction is True
        return answer == reference

    def save(path, payload):
        path.write_text(json.dumps(payload))

    monkeypatch.setitem(sys.modules, "panel_http", SimpleNamespace(post_item=post_item))
    monkeypatch.setitem(
        sys.modules,
        "evaluate",
        SimpleNamespace(BUDGET={"aime": 32768, "mmlu": 32768}, correct=correct, save=save),
    )
    args = ("http://localhost/v1", "checkpoint-p2", tmp_path, knowledge, identity)
    expected = {key: {f"{key}-0": 1} for key in rows}
    assert quick.run_knowledge(*args) == expected
    assert quick.run_knowledge(*args) == expected
    assert sorted(calls) == sorted(refs)
    with pytest.raises(ValueError, match="different evaluation"):
        quick.run_knowledge(*args[:-1], {**identity, "depth": 3})
    (tmp_path / "mmlu-0.json").unlink()
    assert quick.run_knowledge(*args) == expected
    assert calls.count("mmlu-0") == 2 and calls.count("aime-0") == 1


def test_baseline_cache_identity_excludes_only_the_new_candidate():
    plan = {
        "checkpoints": {"baseline": "initial", "candidate": "update-20"},
        "configs_sha256": {"baseline": "initial-conf", "candidate": "20-conf"},
        "weights_sha256": {"baseline": "initial-weights", "candidate": "20-weights"},
        "depths": [1, 2, 3],
        "scored_episodes": 936,
        "seed": 42,
        "knowledge_protocol": {"references_sha256": "reference-revision"},
    }
    key, cached = quick.baseline_cache_plan(plan, "baseline")
    later = copy.deepcopy(plan)
    for name in ("checkpoints", "configs_sha256", "weights_sha256"):
        later[name]["candidate"] = str(later[name]["candidate"]).replace("20", "40")
        assert list(cached[name]) == ["baseline"]
    later.update(depths=[1, 3], scored_episodes=624)
    assert quick.baseline_cache_plan(later, "baseline") == (key, cached)
    for field, value in (
        ("weights_sha256", {"baseline": "changed", "candidate": "40-weights"}),
        ("knowledge_protocol", {"references_sha256": "changed"}),
        ("seed", 43),
    ):
        assert quick.baseline_cache_plan({**later, field: value}, "baseline")[0] != key


def test_five_benchmark_results_identify_the_candidate(scores):
    rows = quick.panel() | {"aime": [{"id": "aime-0"}], "mmlu": [{"id": "mmlu-0"}]}
    before = scores | {"aime": {"aime-0": 0}, "mmlu": {"mmlu-0": 1}}
    after = scores | {"aime": {"aime-0": 1}, "mmlu": {"mmlu-0": 0}}
    got = quick.comparison(before, after, rows, ("baseline", "candidate"))
    assert set(got) == set(rows)
    assert got["aime"]["pass_at_1"] == {"baseline": 0, "candidate": 1, "delta": 1}
    assert got["mmlu"]["per_task_pass_at_1"]["mmlu-0"]["delta"] == -1


def test_dory_e4b_layout_has_a_distinct_identity(tmp_path):
    architecture = "LoopedGemma4E4BForConditionalGeneration"
    config = {
        "architectures": [architecture],
        "loop_reader_layout": "split_qkv",
        "text_config": {"max_position_embeddings": 131072, "num_hidden_layers": 42, "num_kv_shared_layers": 18},
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    assert quick.model_layout(tmp_path) == (architecture, "split_qkv", 131072, 42, 18)

    config.pop("loop_reader_layout")
    config.update(loop_variant="dory", loop_boundary="anchor_gated")
    path.write_text(json.dumps(config))
    assert quick.model_layout(tmp_path) == (architecture, "dory:anchor_gated", 131072, 42, 18)

    config["loop_boundary"] = "anchor_scale_v1"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="anchor-gated Dory E4B"):
        quick.model_layout(tmp_path)
