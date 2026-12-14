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
from competition.gemma12b.answer_scoring import correct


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


@pytest.mark.parametrize(
    ("panel_size", "knowledge_size", "recurrent", "max_passes", "devices_per_depth", "saved_prompt", "selected_domains"),
    [
        ("half", "half", 12, 3, {1: "0", 2: "1", 3: "2"}, None, None),
        ("full", "extended", 12, 3, {1: "0", 2: "1", 3: "2"}, None, None),
        (quick.dev_dataset.NAME, quick.dev_dataset.NAME, 12, 3, {1: "0", 2: "1", 3: "2"}, None, None),
        (quick.dev_dataset.NAME, quick.dev_dataset.NAME, 12, 3, {3: "0,1,2"}, None, None),
        (quick.dev_dataset.NAME, quick.dev_dataset.NAME, 18, 2, {2: "0,1,2"}, "v4", None),
        (quick.dev_dataset.NAME, quick.dev_dataset.NAME, 18, 2, {1: "0", 2: "1,2"}, None, None),
        (quick.dev_dataset.V3_NAME, None, 18, 2, {1: "0", 2: "1,2"}, None, None),
        (quick.dev_dataset.V3_NAME, None, 18, 2, {1: "0", 2: "1,2"}, "v5", None),
        (quick.dev_dataset.V3_NAME, None, 18, 2, {1: "0", 2: "1,2"}, None, ("support", "research")),
    ],
)
def test_candidate_panel_serves_only_the_candidate_and_frozen_customer(
    tmp_path, monkeypatch, panel_size, knowledge_size, recurrent, max_passes, devices_per_depth, saved_prompt,
    selected_domains,
):
    candidate = tmp_path / "update-20"
    candidate.mkdir()
    (candidate / "model.safetensors").touch()
    scope = "three" if panel_size == quick.dev_dataset.V3_NAME else "five"
    out = tmp_path / (f"eval-20-pass1-{panel_size}-{scope}-p2-support-{saved_prompt}" if saved_prompt else "report")
    expected_prompt = saved_prompt or quick.support_prompt.SUPPORT_ROLE_GUIDANCE_VERSION
    budget_args = ["--research-tool-budget", "45"] if panel_size == quick.dev_dataset.NAME else []
    expected_budget = 45 if budget_args else 30
    domain_args = ["--domains", *selected_domains] if selected_domains else []
    domains = selected_domains or quick.DOMAINS
    customer = tmp_path / "frozen-customer"
    agent_rows = {"support": [{"id": "s0", "domain": "airline"}, {"id": "s1", "domain": "retail"}]}
    agent_rows.update({key: [{"id": key}] for key in ("research", "app")})
    knowledge_rows = {key: [{"id": key}] for key in ("aime", "mmlu")} if knowledge_size else {}
    measured_rows = {key: agent_rows[key] for key in domains} | knowledge_rows
    bench_scores = {key: {row["id"]: 1 for row in rows} for key, rows in measured_rows.items()}
    knowledge = (knowledge_rows, {}, {"panel": knowledge_size}) if knowledge_size else None
    starts = []

    def save(path, payload):
        path.write_text(json.dumps(payload))

    def weights(path):
        return {candidate: "trained-weights", customer: "customer-weights"}[path]

    @contextmanager
    def server(checkpoint, _name, _port, devices, _log, **_kwargs):
        assert checkpoint == customer and devices == "3"
        yield

    def run_depth(
        checkpoint, weights, depth, output, *, knowledge, candidate_panel, devices, support_prompt_version,
        research_tool_budget, research_section_mode, appworld_mode, domains,
    ):
        assert checkpoint == candidate and weights == "trained-weights" and candidate_panel == panel_size
        assert knowledge is None if knowledge_size is None else knowledge[0] == knowledge_rows
        assert output == out / "candidate" / f"p{depth}"
        assert devices == devices_per_depth[depth]
        assert support_prompt_version == expected_prompt
        assert research_tool_budget == expected_budget
        assert research_section_mode == "label"
        assert appworld_mode == "fixed"
        assert domains == (selected_domains or quick.DOMAINS)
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
    monkeypatch.setattr(quick, "panel", lambda *, size: agent_rows if size == panel_size else pytest.fail(size))
    monkeypatch.setattr(
        quick, "knowledge_panel", lambda _, size: knowledge if size == knowledge_size else pytest.fail(size)
    )
    monkeypatch.setattr(quick, "model_layout", lambda _: ("e4b", "split_qkv", 131072, 42, 18, recurrent, max_passes))
    monkeypatch.setattr(quick, "run_depth", run_depth)
    monkeypatch.setattr(quick.dev_dataset, "load", lambda *, panel: (None, f"{panel}-identity"))
    monkeypatch.setenv("HALO_OPRD_ROLLOUT", "1")
    monkeypatch.setattr(
        sys, "argv",
        ["eval", "--checkpoint", str(candidate), "--output", str(out), f"--{panel_size}-panel",
         "--depths", *map(str, devices_per_depth), *budget_args, *domain_args],
    )

    quick.main()
    quick.main()
    assert sorted(starts) == sorted(devices_per_depth)
    plan = quick.read(out / "plan.json")
    assert plan["panel"] == panel_size
    if knowledge_size:
        assert plan["knowledge_protocol"]["panel"] == knowledge_size
    else:
        assert "knowledge_protocol" not in plan
        assert set(plan["task_ids"]) == set(domains)
        assert plan["research_cached_prompt_accounting"]
    assert plan["checkpoints"] == {"candidate": str(candidate)}
    assert plan["scored_episodes"] == sum(map(len, bench_scores.values())) * len(devices_per_depth)
    assert plan["research_tool_budget"] == expected_budget
    assert plan.get("research_section_mode") == ("label" if "research" in domains else None)
    if panel_size in quick.dev_dataset.PANEL_NAMES:
        assert plan["dev_dataset_sha256"] == f"{panel_size}-identity"
        assert plan["appworld_max_episode_output_tokens"] == quick.dev_dataset.APPWORLD_MAX_EPISODE_OUTPUT_TOKENS
        assert plan["support_customer_max_output_tokens"] == quick.dev_dataset.SUPPORT_CUSTOMER_MAX_OUTPUT_TOKENS
        assert plan["support_agent_prompt"] == quick.support_prompt.guidance_identity(expected_prompt)
        assert plan["sequences_per_replica"] == plan["research_workers"] == 32
        assert plan["student_replicas_by_depth"] == {str(k): len(v.split(",")) for k, v in devices_per_depth.items()}
    summary = quick.read(out / "summary.json")
    assert summary["panel"] == panel_size
    assert summary["research_tool_budget"] == expected_budget
    assert summary.get("research_section_mode") == plan.get("research_section_mode")
    assert plan.get("appworld_mode") == ("fixed" if "app" in domains else None)
    assert summary.get("appworld_mode") == plan.get("appworld_mode")
    assert summary.get("support_agent_prompt") == plan.get("support_agent_prompt")
    assert set(summary["scores"]) == {"candidate"}
    assert set(summary["by_depth"]) == {f"p{depth}" for depth in devices_per_depth}
    assert all(metrics["support"]["macro_success_at_1"] == 1 for metrics in summary["by_depth"].values())


@pytest.mark.parametrize(
    ("candidate_panel", "domains"),
    [(panel, quick.DOMAINS) for panel in (None, "full", *quick.dev_dataset.PANEL_NAMES)]
    + [(quick.dev_dataset.V3_NAME, ("support", "research"))],
)
@pytest.mark.parametrize(("recurrent", "max_passes"), [(12, 3), (18, 2)])
def test_pass_at_one_resumes_one_native_worker_per_domain(
    tmp_path, monkeypatch, scores, candidate_panel, domains, recurrent, max_passes
):
    checkpoint = tmp_path / "checkpoint"
    folder = tmp_path / "p2"
    calls = []

    def save(path, payload):
        path.write_text(json.dumps(payload))

    @contextmanager
    def server(_checkpoint, _alias, _port, _gpu, log, **options):
        assert options["sequences_per_replica"] == (32 if candidate_panel in quick.dev_dataset.PANEL_NAMES else 16)
        assert ("HALO_REPORT_CACHED_PROMPT_TOKENS=1" in options["launch_command"]) == (
            candidate_panel == quick.dev_dataset.V3_NAME
        )
        log.write_text(f"Looped Gemma: 2 passes, 42 physical layers, {24 + recurrent} independent KV slots.")
        yield "http://localhost/v1"

    def model_identity(url, alias):
        return {"id": alias, "root": str(checkpoint), "max_model_len": 131072}

    def run_worker(command, **options):
        key = command[command.index("--worker") + 1]
        seed = int(command[command.index("--seed") + 1])
        out = Path(command[command.index("--output") + 1])
        calls.append((key, seed))
        assert out == folder / "seed-42" / key
        assert ("--full-panel" in command) == (candidate_panel == "full")
        for name in quick.dev_dataset.PANEL_NAMES:
            assert (f"--{name}-panel" in command) == (candidate_panel == name)
        if key == "research":
            assert command[command.index("--research-tool-budget") + 1] == "30"
            assert command[command.index("--research-section-mode") + 1] == "label"
        else:
            assert "--research-tool-budget" not in command
            assert "--research-section-mode" not in command
        name = "pilot-scores.json" if key == "app" and candidate_panel is None else "scores.json"
        result = {"scores": scores[key], **({"section_mode": "label"} if key == "research" else {})}
        if key == "app":
            assert command[command.index("--appworld-mode") + 1] == "fixed"
            result.update(appworld_mode="fixed", prompt_sha256=quick.APPWORLD_PROMPTS["fixed"])
        else:
            assert "--appworld-mode" not in command
        save(out / name, result)
        if key == "support" and candidate_panel in quick.dev_dataset.PANEL_NAMES:
            version = command[command.index("--support-prompt-version") + 1]
            assert version == quick.support_prompt.SUPPORT_ROLE_GUIDANCE_VERSION
            save(out / "support-protocol.json", {"support_agent_prompt": quick.support_prompt.guidance_identity(version)})

    monkeypatch.setitem(
        sys.modules,
        "agent_eval",
        SimpleNamespace(AGENTS=tmp_path, USER_PORT=1234, python_for=lambda _: sys.executable, server=server),
    )
    monkeypatch.setitem(sys.modules, "agents", SimpleNamespace(support=SimpleNamespace(model_identity=model_identity)))
    monkeypatch.setitem(sys.modules, "evaluate", SimpleNamespace(save=save))
    monkeypatch.setattr(quick, "model_layout", lambda _: ("e4b", "split_qkv", 131072, 42, 18, recurrent, max_passes))
    monkeypatch.setattr(quick.subprocess, "run", run_worker)
    if candidate_panel == quick.dev_dataset.V3_NAME:
        monkeypatch.setattr(quick, "panel", lambda *, size: {
            name: [{"id": item} for item in items] for name, items in scores.items()
        } if size == candidate_panel else pytest.fail(size))

    expected_scores = {key: scores[key] for key in domains}
    options = {"candidate_panel": candidate_panel, "domains": domains}
    assert quick.run_depth(checkpoint, "weights", 2, folder, **options) == expected_scores
    assert quick.run_depth(checkpoint, "weights", 2, folder, **options) == expected_scores
    with pytest.raises(ValueError, match="Research tool budget"):
        quick.run_depth(checkpoint, "weights", 2, folder, research_tool_budget=45, **options)
    with pytest.raises(ValueError, match="section mode"):
        quick.run_depth(checkpoint, "weights", 2, folder, research_section_mode="strict", **options)
    assert sorted(calls) == sorted((domain, 42) for domain in domains)
    path = folder / "scores.json"
    expected = {"metric": "pass@1", "seed": 42, "scores": expected_scores, "research_section_mode": "label"}
    if "app" in domains:
        expected["appworld_mode"] = "fixed"
        with pytest.raises(ValueError, match="AppWorld mode"):
            quick.run_depth(checkpoint, "weights", 2, folder, appworld_mode="original", **options)
    if candidate_panel == quick.dev_dataset.V3_NAME:
        expected.update(depth=2, weights_sha256="weights")
    if candidate_panel in quick.dev_dataset.PANEL_NAMES:
        assert quick.read(path) == {**expected, "support_agent_prompt": quick.support_prompt.guidance_identity()}
        save(path, expected)
        with pytest.raises(ValueError, match="support prompt"):
            quick.run_depth(checkpoint, "weights", 2, folder, **options)
    else:
        assert quick.read(path) == expected


@pytest.mark.parametrize("panel_size", ["full", *quick.dev_dataset.PANEL_NAMES])
def test_support_worker_uses_guidance_for_pinned_panels(tmp_path, monkeypatch, panel_size):
    rows = [{"id": domain} for domain in quick.support_prompt.SUPPORT_DOMAINS]
    monkeypatch.setattr(quick, "panel", lambda **_: {"support": rows})
    native = SimpleNamespace(MAX_TOKENS=32_768)

    def run(args, **kwargs):
        assert kwargs["panel"] == rows
        if panel_size in quick.dev_dataset.PANEL_NAMES:
            assert kwargs["support_role_guidance"] == quick.support_prompt.SUPPORT_ROLE_GUIDANCE_VERSION
            assert kwargs["customer_max_tokens"] == quick.dev_dataset.SUPPORT_CUSTOMER_MAX_OUTPUT_TOKENS
        else:
            assert kwargs["support_role_guidance"] is False and kwargs["customer_max_tokens"] == native.MAX_TOKENS

    native.run = run
    monkeypatch.setitem(sys.modules, "support", native)
    quick.worker(SimpleNamespace(worker="support", candidate_panel=panel_size, output=tmp_path, seed=42))


@pytest.mark.parametrize("budget", [30, 45])
def test_dev_v2_research_worker_uses_32_slots(tmp_path, monkeypatch, budget):
    rows = [{"id": str(i)} for i in range(101)]
    monkeypatch.setattr(quick, "panel", lambda **_: {"research": rows})
    seen = []

    async def run(output, model, url, workers, *, panel, seed, tool_budget, section_mode):
        seen.append(workers)
        assert section_mode == "strict"
        assert panel == rows and seed == 42 and tool_budget == budget

    monkeypatch.setitem(sys.modules, "research", SimpleNamespace(run=run))
    quick.worker(
        SimpleNamespace(
            worker="research",
            candidate_panel=quick.dev_dataset.NAME,
            output=tmp_path,
            model="example",
            base_url="http://localhost/v1",
            seed=42,
            research_tool_budget=budget,
            research_section_mode="strict",
        )
    )
    assert seen == [32]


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
    refs = {"aime-0": 314, "mmlu-0": "C"}
    answers = {"aime-0": r"Therefore $\boxed{314}$.", "mmlu-0": "C"}
    knowledge = (rows, refs, {"references_sha256": "pinned"})
    identity = {"depth": 2, "weights_sha256": "original"}
    calls = []

    def post_item(url, model, row, budget):
        assert url == "http://localhost/v1" and model == "checkpoint-p2"
        assert row == rows[row["source"]][0] and budget == 32768
        key = row["id"]
        calls.append(key)
        finish = "stop" if row["source"] == "aime" and calls.count(key) == 1 else "length"
        return {"id": key, "answer": answers[key], "finish_reason": finish}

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
    (tmp_path / "aime-0.json").unlink()
    assert quick.run_knowledge(*args) == {"aime": {"aime-0": 0}, "mmlu": {"mmlu-0": 1}}
    assert calls.count("mmlu-0") == 1 and calls.count("aime-0") == 2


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
    assert quick.model_layout(tmp_path) == (architecture, "split_qkv", 131072, 42, 18, 12, 3)
    path.write_text(json.dumps({**config, "inkling_arch_version": "2.0"}))
    assert quick.model_layout(tmp_path) == (architecture, "split_qkv", 131072, 42, 18, 18, 2)

    config.pop("loop_reader_layout")
    config.update(loop_variant="dory", loop_boundary="anchor_gated")
    path.write_text(json.dumps(config))
    assert quick.model_layout(tmp_path) == (architecture, "dory:anchor_gated", 131072, 42, 18, 12, 3)

    for removed_architecture, boundary in (
        ("LoopedGemma4E4BForConditionalGeneration", "anchor_unit_sum"),
        ("LoopedGemmaForConditionalGeneration", "anchor_scale_v1"),
        ("LoopedGemmaForConditionalGeneration", "l2"),
    ):
        config.update(architectures=[removed_architecture], loop_boundary=boundary)
        path.write_text(json.dumps(config))
        with pytest.raises(ValueError, match="Expected a converted Inkling or Dory E4B checkpoint"):
            quick.model_layout(tmp_path)
