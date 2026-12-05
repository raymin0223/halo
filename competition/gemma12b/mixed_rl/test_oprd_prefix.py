"""Validate exact-prefix scheduling without loading a model."""

from array import array
from types import SimpleNamespace

import pytest

from competition.gemma12b.mixed_rl.oprd_prefix import can_reuse_prefixes, replay_prefixes
from competition.gemma12b.mixed_rl.oprd_replay import ReplayTurn


def turn(prompt, actions, *, depth=2, group="same", domain="app", advantage=0.5, top_k=-1, top_p=1.0):
    return ReplayTurn(
        domain,
        group,
        0,
        depth,
        advantage,
        array("I", prompt),
        array("I", actions),
        array("f", [-3.0] * len(actions)),
        top_k,
        top_p,
        1.0,
    )


def test_exact_prefix_sharing_across_nonadjacent_turns_and_domains():
    a = turn([2, 3], [4, 42])
    divergent = turn([2, 3, 5], [8, 9])
    extension = turn([2, 3, 4, 8], [10, 11], group="other", domain="research", advantage=-0.5, top_k=4, top_p=0.8)
    same_predictors = turn([2, 3, 4], [99], group="third", domain="support")
    other_depth = turn([2, 3, 4, 8], [10, 11], depth=3)
    rows = [a, divergent, extension, same_predictors, other_depth]
    shared, sibling, deeper = replay_prefixes(rows, reuse=True)
    assert len(replay_prefixes(rows, reuse=False)) == len(rows)
    assert shared.turns == [a, extension, same_predictors]
    assert shared.actions == 5
    assert list(shared.input_ids) == [2, 3, 4, 8, 10]
    assert sibling.turns == [divergent]
    assert deeper.turns == [other_depth]
    assert [shared.loop_num_passes, sibling.loop_num_passes, deeper.loop_num_passes] == [2, 2, 3]


def test_action_budget_finds_open_descendant_and_retains_large_standalone_call():
    short = turn([2], [3, 77])
    full = turn([2, 3, 4], [5, 6, 7, 8])
    open_branch = turn([2, 3, 7], [8, 9])
    oversized = turn([2, 3, 9], [9, 10, 11, 12, 13])
    first, second, third = replay_prefixes([short, full, open_branch, oversized], reuse=True, max_actions=4)
    assert first.turns == [short, open_branch]
    assert first.actions == 4
    assert second.turns == [full]
    assert third.turns == [oversized]
    assert third.actions == 5
    assert not replay_prefixes([], reuse=True)
    with pytest.raises(ValueError, match="action budget"):
        replay_prefixes([short], reuse=True, max_actions=0)


def test_only_causal_length_independent_gemma_can_share_inputs():
    text = SimpleNamespace(
        layer_types=["sliding_attention", "full_attention"],
        rope_parameters={
            "sliding_attention": {"rope_type": "default"},
            "full_attention": {"rope_type": "proportional"},
        },
        use_bidirectional_attention="vision",
        attention_dropout=0.0,
    )
    config = SimpleNamespace(model_type="gemma4_unified", get_text_config=lambda: text)
    model = SimpleNamespace(config=config)
    assert can_reuse_prefixes(model)
    text.use_bidirectional_attention = "all"
    assert not can_reuse_prefixes(model)
    text.use_bidirectional_attention = None
    text.attention_dropout = 0.1
    assert not can_reuse_prefixes(model)
    text.attention_dropout = 0.0
    text.rope_parameters["full_attention"]["rope_type"] = "dynamic"
    assert not can_reuse_prefixes(model)
    assert not can_reuse_prefixes(SimpleNamespace())
