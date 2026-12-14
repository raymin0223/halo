"""Exercise the paired evaluation and its native worker commands without starting GPU servers."""

import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from competition.gemma12b.reproduce import evaluate_v6 as runner

ROWS = {
    "support": [
        {"id": "a", "task_id": "01", "domain": "airline"},
        {"id": "b", "task_id": "02", "domain": "retail"},
        {"id": "c", "task_id": "03", "domain": "telecom"},
        {"id": "d", "task_id": "04", "domain": "telecom"},
    ],
    "research": [{"id": "r"}],
    "app": [{"id": "w"}],
}


def emit(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def fake_worker(folder, key, model, weights, seed, section_mode, appworld_mode):
    protocol = {"seed": seed}
    scores = {}
    app_identity = {}
    if key == "app":
        app_identity = {"appworld_mode": appworld_mode, "prompt_sha256": runner.quick.APPWORLD_PROMPTS[appworld_mode]}
    for row in ROWS[key]:
        uid = row["id"]
        if key == "support":
            scores[uid] = int(uid == "a")
            protocol.update(
                checkpoint_sha256=weights,
                agent={"id": model},
                support_agent_prompt=runner.PROMPT,
                panel_digest=runner.support.sha(ROWS[key]),
                llm_args={"simulator": {"max_tokens": runner.dev.SUPPORT_CUSTOMER_MAX_OUTPUT_TOKENS}},
            )
            emit(
                folder / "support-trials" / f"{runner.support.sha(uid)}.json",
                {
                    "seed": seed,
                    "task_id": row["task_id"],
                    "reward_info": {"reward": scores[uid]},
                    "messages": [
                        {"role": "assistant", "usage": None},
                        {"role": "user", "usage": {"completion_tokens": 5_000}},
                        {"role": "assistant", "usage": {"completion_tokens": seed}},
                        {"role": "assistant", "usage": {"completion_tokens": 3}},
                    ],
                },
            )
        elif key == "research":
            scores[uid] = int(seed == 43)
            protocol.update(checkpoint=weights, budget=runner.dev.V3_RESEARCH_TOOL_BUDGET, model=model, ids=[uid])
            protocol["section_mode"] = section_mode
            emit(
                folder / "trajectories" / f"{uid}.json",
                {
                    "sample_id": uid,
                    "is_correct": scores[uid],
                    "model": model,
                    "total_completion_tokens": 2 * seed,
                },
            )
        else:
            scores[uid] = int(seed == 44)
            protocol.update(
                checkpoint_sha256=weights,
                model=model,
                ids=[uid],
                max_episode_output_tokens=runner.dev.APPWORLD_MAX_EPISODE_OUTPUT_TOKENS,
                **app_identity,
            )
            episode = {"id": uid, "score": scores[uid], "output_tokens": 500, **app_identity}
            emit(folder / "tasks" / f"{uid}.json", episode)
    result = {"scores": scores, **app_identity}
    if key == "research":
        result["section_mode"] = section_mode
    emit(folder / ("support-protocol.json" if key == "support" else "protocol.json"), protocol)
    emit(folder / "scores.json", result)


@pytest.fixture
def jobs(tmp_path, monkeypatch):
    stock, customer, candidate = [tmp_path / name for name in ("stock", "customer", "candidate")]
    text = {
        "num_hidden_layers": 42,
        "num_kv_shared_layers": 18,
        "hidden_size": 2560,
        "hidden_size_per_layer_input": 256,
        "max_position_embeddings": 131072,
    }
    for path in (stock, customer, candidate):
        config = {"architectures": [runner.STOCK_E4B_ARCHITECTURE], "model_type": "gemma4", "text_config": text}
        if path == candidate:
            config.update(
                architectures=["LoopedGemma4E4BForConditionalGeneration"],
                loop_reader_layout="split_qkv",
                loop_gate_rank=64,
                inkling_arch_version="6.0",
                **runner.DIFFERENTIAL_CONFIG,
            )
        emit(path / "config.json", config)
        for name in (
            "chat_template.jinja",
            "tokenizer_config.json",
            "tokenizer.json",
            "generation_config.json",
            "model.safetensors",
        ):
            (path / name).write_text(path.name)
    starts, calls = [], []

    @contextmanager
    def server(path, alias, port, devices, log, **kwargs):
        starts.append((path.name, port, devices))
        if path != customer:
            assert "HALO_REPORT_CACHED_PROMPT_TOKENS=1" in kwargs["launch_command"]
            assert os.environ["HALO_OPRD_ROLLOUT"] == "0"
        if path == candidate:
            depth = int(alias[-1])
            log.write_text(
                f"Looped Gemma: {depth} passes, 42 physical layers, {24 + 18 * (depth - 1)} independent KV slots."
            )
        yield f"http://127.0.0.1:{port}/v1"

    def run(command, **kwargs):
        def option(name):
            return command[command.index(name) + 1]

        seed, model = int(option("--seed")), option("--model")
        folder, key = Path(option("--output")), option("--worker")
        calls.append((key, seed, model))
        assert folder.parent.name == f"seed-{seed}"
        assert "--dev-v3.0-panel" in command
        assert kwargs["env"]["HALO_TAU2_USER_MODEL"] == "gemma-base"
        assert kwargs["env"]["HALO_TAU2_USER_BASE_URL"] == f"http://127.0.0.1:{runner.USER_PORT}/v1"
        if key == "research":
            assert option("--research-tool-budget") == "30"
        if key == "support":
            assert option("--support-prompt-version") == "v6"
        mode = option("--research-section-mode") if key == "research" else None
        app_mode = option("--appworld-mode") if key == "app" else None
        fake_worker(folder, key, model, kwargs["env"]["HALO_EVAL_CHECKPOINT_SHA256"], seed, mode, app_mode)

    def served(url, alias):
        model = stock if alias.startswith("gemma-stock") else candidate
        return {"id": alias, "root": str(model), "max_model_len": 131072}

    monkeypatch.setattr(runner, "STOCK", stock)
    monkeypatch.setattr(runner, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(runner, "directory", lambda _: customer)
    monkeypatch.setattr(runner, "STOCK_WEIGHTS", "stock")
    monkeypatch.setattr(runner, "BASE_WEIGHTS", "customer")
    monkeypatch.setattr(runner, "weights_digest", lambda path: (path / "model.safetensors").read_text())
    monkeypatch.setattr(runner, "check_assets", lambda rows: None)
    monkeypatch.setattr(runner.dev, "load", lambda panel: ({"rows": ROWS}, panel))
    monkeypatch.setattr(runner, "server", server)
    monkeypatch.setattr(sys.modules["agent_eval"], "server", server)
    monkeypatch.setattr(sys.modules["agent_eval"], "python_for", lambda _: "python")
    monkeypatch.setattr(sys.modules["agents"].support, "model_identity", served)
    monkeypatch.setattr(runner.quick.subprocess, "run", run)
    for name in ("HALO_OPRD_ROLLOUT", "HALO_NATIVE_SCREEN", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    out = tmp_path / "results"
    return SimpleNamespace(
        cli=["--checkpoint", str(candidate), "--output", str(out)],
        out=out,
        starts=starts,
        calls=calls,
        stock=stock,
        candidate=candidate,
    )


def test_strict_section_mode_is_recorded_and_cannot_resume_as_label(jobs):
    runner.main([*jobs.cli, "--research-section-mode", "strict"])
    assert runner.quick.read(jobs.out / "summary.json")["research_section_mode"] == "strict"
    with pytest.raises(ValueError, match="Evaluation plan changed"):
        runner.main(jobs.cli)


def test_appworld_mode_and_hash_are_checked(jobs):
    cli = [*jobs.cli, "--seed", "42"]
    original = [*cli, "--appworld-mode", "original"]
    runner.main(original)
    assert runner.quick.read(jobs.out / "summary.json")["appworld_mode"] == "original"
    with pytest.raises(ValueError, match="Evaluation plan changed"):
        runner.main(cli)
    evidence = jobs.out / "p2/trial-42/seed-42/app/tasks/w.json"
    emit(evidence, {**runner.quick.read(evidence), "prompt_sha256": runner.quick.APPWORLD_PROMPTS["fixed"]})
    with pytest.raises(ValueError, match="Unexpected AppWorld episode"):
        runner.main(original)


def test_matched_seeds_and_native_evidence(jobs):
    runner.main(jobs.cli)
    assert len(jobs.starts) == 10
    assert len(jobs.calls) == 27
    assert {s for _, s, _ in jobs.calls} == {42, 43, 44}
    assert len(set(jobs.calls)) == 27
    assert set(jobs.starts) == {
        ("stock", runner.PORTS["base"], "0"),
        ("customer", runner.USER_PORT, "3"),
        ("candidate", runner.PORTS["p1"], "1"),
        ("candidate", runner.PORTS["p2"], "2"),
    }
    summary = runner.quick.read(jobs.out / "summary.json")
    assert summary["research_section_mode"] == "label"
    assert summary["appworld_mode"] == "fixed"
    assert summary["appworld_prompt_sha256"] == runner.quick.APPWORLD_PROMPTS["fixed"]
    assert summary["scored_episodes"] == 54
    for label in ("base", "p1", "p2"):
        for seed in (42, 43, 44):
            row = summary["per_seed"][label][str(seed)]
            assert row["support"]["mean_completion_tokens"] == seed + 3
            assert row["research"]["mean_completion_tokens"] == 2 * seed
            assert row["support"]["macro_success_at_1"] == pytest.approx(1 / 3)
            assert row["support"]["micro_success_at_1"] == 0.25
        agg = summary["aggregate"][label]
        assert agg["support"]["episodes"] == 12 and agg["support"]["correct"] == 3
        assert agg["support"]["macro_success_at_1"] == pytest.approx(1 / 3)
        assert agg["support"]["micro_success_at_1"] == 0.25
        assert agg["research"]["mean_completion_tokens"] == 86
        assert agg["research"]["mean_pass_at_1"] == pytest.approx(1 / 3)
        assert agg["app"]["mean_completion_tokens"] == 500
        assert agg["app"]["correct"] == 1
        assert summary["agent_mean_pct"][label] == pytest.approx(100 * (0.25 + 1 / 3 + 1 / 3) / 3)
    runner.main(jobs.cli)
    assert len(jobs.starts) == 10 and len(jobs.calls) == 27


def test_preflight_single_without_launch_or_digest(jobs, monkeypatch, capsys):
    monkeypatch.setattr(runner, "weights_digest", lambda _: pytest.fail("unexpected weight read"))
    runner.main([*jobs.cli, "--preflight", "--depths", "2", "--seeds", "44", "--single"])
    plan = json.loads(capsys.readouterr().out)
    assert list(plan["models"]) == ["p2"] and plan["seeds"] == [44]
    assert plan["scored_episodes"] == 6
    assert not jobs.starts and not jobs.out.exists()
    args = [*jobs.cli, "--checkpoint", str(jobs.stock), "--single", "--preflight"]
    runner.main(args)
    assert list(json.loads(capsys.readouterr().out)["models"]) == ["base"]
    with pytest.raises(ValueError, match="only depth 1"):
        runner.main([*args, "--depths", "2"])


def test_incompatible_or_unowned_output_fails_before_server_start(jobs):
    cli = [*jobs.cli, "--single", "--depths", "2", "--seeds", "43"]
    runner.main(cli)
    assert len(jobs.starts) == 2
    with pytest.raises(ValueError, match="plan changed"):
        runner.main([*cli, "--seeds", "44"])
    (jobs.candidate / "model.safetensors").write_text("other")
    with pytest.raises(ValueError, match="plan changed"):
        runner.main(cli)
    (jobs.out / "plan.json").unlink()
    with pytest.raises(ValueError, match="original plan"):
        runner.main(cli)
    assert len(jobs.starts) == 2


def test_bad_evidence_is_never_pooled(jobs):
    cli = [*jobs.cli, "--single", "--depths", "2", "--seeds", "43"]
    runner.main(cli)
    path = jobs.out / "p2/trial-43/seed-43/app/protocol.json"
    emit(path, {**runner.quick.read(path), "seed": 42})
    with pytest.raises(ValueError, match="Wrong seed"):
        runner.main(cli)
    assert len(jobs.starts) == 2


def test_cached_lengths_require_matching_depth_and_assistant_usage(jobs):
    cli = [*jobs.cli, "--single", "--depths", "2", "--seeds", "43"]
    runner.main(cli)
    folder = jobs.out / "p2/trial-43/seed-43/support"
    path = folder / "support-protocol.json"
    protocol = runner.quick.read(path)
    emit(path, {**protocol, "agent": {"id": "gemma-candidate-p1"}})
    with pytest.raises(ValueError, match="Wrong served model"):
        runner.main(cli)
    emit(path, protocol)
    episode = next((folder / "support-trials").glob("*.json"))
    data = runner.quick.read(episode)
    data["messages"][-1]["usage"] = None
    emit(episode, data)
    with pytest.raises(ValueError, match="Missing or invalid assistant usage"):
        runner.main(cli)
    assert len(jobs.starts) == 2


@pytest.mark.parametrize(
    "args",
    [
        ["--seeds", "42", "42"],
        ["--seeds", "-1"],
        ["--gpus", "1", "1"],
        ["--depths", "2", "2"],
    ],
)
def test_invalid_options(jobs, args):
    with pytest.raises(SystemExit):
        runner.main([*jobs.cli, *args])
    assert not jobs.starts


@pytest.mark.parametrize("seed", [42, 43, 44])
@pytest.mark.parametrize("domain", ["support", "research", "app"])
def test_worker_accepts_selected_seed(jobs, seed, domain, monkeypatch):
    argv = ["eval", *jobs.cli, "--worker", domain, "--seed", str(seed), "--dev-v3.0-panel"]
    monkeypatch.setattr(sys, "argv", argv)
    seen = []
    monkeypatch.setattr(runner.quick, "worker", lambda args: seen.append(args.seed))
    runner.quick.main()
    assert seen == [seed]


@pytest.mark.parametrize("stock", [True, False])
def test_judging_command_scores_one_model_once(jobs, stock):
    args = [*jobs.cli, "--seed", "43"]
    if stock:
        args.extend(["--checkpoint", str(jobs.stock)])
    runner.main(args)
    plan = runner.quick.read(jobs.out / "plan.json")
    label = "base" if stock else "p2"
    assert list(plan["models"]) == [label]
    assert plan["models"][label]["depth"] == (1 if stock else 2)
    assert plan["seeds"] == [43]
    assert plan["scored_episodes"] == sum(map(len, ROWS.values()))
    assert len(jobs.calls) == 3 and {seed for _, seed, _ in jobs.calls} == {43}
    assert {devices for _, _, devices in jobs.starts} == {"0,1,2", "3"}


@pytest.mark.parametrize("extra", [["--seeds", "42", "43"], ["--depths", "1", "2"], ["43"]])
def test_one_seed_disallows_multiple_arms_or_trials(jobs, extra):
    with pytest.raises(SystemExit):
        runner.main([*jobs.cli, "--seed", "42", *extra])
    assert not jobs.calls


@pytest.mark.parametrize("stock", [True, False])
def test_judge_hub_id_and_seed(jobs, stock, monkeypatch):
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        return str(jobs.candidate)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download))
    model = runner.STOCK_ID if stock else "example/v6"
    cli = ["--model", model, "--seed", "44", "--output", str(jobs.out)]
    runner.main(cli)
    if stock:
        assert not calls
    else:
        assert calls[0]["token"] is False and calls[0]["repo_id"] == model
    timing = runner.quick.read(jobs.out / "trial-timing.json")
    assert timing["model"] == ("base" if stock else "p2")
    assert timing["seed"] == 44
    assert timing["seconds_excluding_vllm_startup"] == pytest.approx(
        timing["wall_seconds"] - timing["customer_startup_seconds"] - timing["model_startup_seconds"]
    )
    runner.main(cli)
    assert runner.quick.read(jobs.out / "trial-timing.json") == timing


def test_hub_id_requires_one_seed(jobs):
    with pytest.raises(SystemExit):
        runner.main(["--model", runner.STOCK_ID, "--output", str(jobs.out)])
