"""Test AgentHop section handling without starting a model server."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from competition.gemma12b.agents import research


class Lookup:
    """Small stand-in for the pinned harness's bare alias and explicit header lookup."""

    @staticmethod
    def _alias_to_index(alias):
        return {"A": 0, "B": 1, "AA": 26}.get(alias, -1)

    @staticmethod
    def _match_section(query, sections):
        for i, row in enumerate(sections):
            if query == row["header"]:
                return i
        index = Lookup._alias_to_index(query)
        return index if 0 <= index < len(sections) else None


def test_exact_combined_label_only():
    sections = [{"header": "Introduction"}, {"header": "A (short) title"}]
    assert research.resolve_section("(A) Introduction", sections, Lookup) == "A"
    assert research.resolve_section("(B) A (short) title", sections, Lookup) == "B"
    for key in ["A", "(A)", "Intro", "Introduction", "(B) Introduction", "(A) introduction", "(Z) X", "", None]:
        assert research.resolve_section(key, sections, Lookup) == key
    assert research.resolve_section("(A) Introduction", [], Lookup) == "(A) Introduction"
    sections.append({"header": "(A) Introduction"})
    assert research.resolve_section("(A) Introduction", sections, Lookup) == "(A) Introduction"
    sections.extend({"header": str(i)} for i in range(3, 27))
    assert research.resolve_section("(AA) 26", sections, Lookup) == "AA"


@pytest.mark.skipif(not (research.CODE / "testbed/tools.py").exists(), reason="Local AgentHop assets required")
def test_pinned_harness_preserves_raw_arguments_cost_and_grade(monkeypatch):
    monkeypatch.syspath_prepend(str(research.CODE))
    monkeypatch.syspath_prepend(str(research.CODE / "testbed"))
    import tools
    from testbed import harness

    sample = {
        "id": "fixture",
        "depth": 1,
        "question": "Choose one.",
        "question_type": "single-target",
        "options": ["one", "two", "three", "four"],
        "correct_index": 0,
        "seed_paper_id": "p",
        "seed_title": "Demo",
        "graph": {"nodes": {"p": {"arxivId": "paper"}}, "edges": {}},
        "paper_pool": {"paper": {"sections": [{"header": "Introduction", "text": "body"}]}},
    }

    async def chat(messages, config):
        if messages[-1]["role"] == "tool":
            name, args = "submit_answer", {"answer": "A", "reasoning": "test"}
        else:
            name, args = "read_section", {"paper_id": "p", "section": "(A) Introduction"}
        call = SimpleNamespace(id=name, function=SimpleNamespace(name=name, arguments=json.dumps(args)))
        choice = SimpleNamespace(message=SimpleNamespace(tool_calls=[call], content=None))
        return SimpleNamespace(choices=[choice], usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5))

    async def compare():
        jobs = [
            research.sample_runner(harness, tools, chat, mode)(sample, harness.HarnessConfig(max_turns=2))
            for mode in ("label", "strict")
        ]
        return await asyncio.gather(*jobs)

    original = (harness.AgentHopTools, harness.call_openai_async)
    label, strict = asyncio.run(compare())
    assert (harness.AgentHopTools, harness.call_openai_async) == original
    for trial in (label, strict):
        assert trial.is_correct and trial.budget_used == 5 and trial.terminated_by == "answer"
        assert trial.turns[0].tool_calls[0]["args"]["section"] == "(A) Introduction"
        assert trial.turns[0].tool_results[0]["cost"] == 5
    assert label.turns[0].tool_results[0]["output"] == "=== Introduction ===\n\nbody"
    assert "not found" in strict.turns[0].tool_results[0]["output"]
