"""Group replay turns whose causal predictor inputs are exact token prefixes."""

from array import array
from dataclasses import dataclass
from itertools import groupby
from operator import itemgetter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from competition.gemma12b.mixed_rl.oprd_replay import ReplayTurn


def can_reuse_prefixes(model_or_config):
    """Check that plain-text Gemma predictors are causal and length-independent."""
    config = getattr(model_or_config, "config", model_or_config)
    if getattr(config, "model_type", None) not in {"gemma4", "gemma4_unified"}:
        return False
    text = config.get_text_config()
    if (
        text.attention_dropout != 0
        or text.use_bidirectional_attention not in (None, "vision")
        or getattr(text, "enable_moe_block", False)
    ):
        return False
    return all(
        text.rope_parameters.get(kind, {}).get("rope_type") in {"default", "proportional"}
        for kind in set(text.layer_types)
    )


@dataclass(slots=True)
class ReplayPrefix:
    turns: list["ReplayTurn"]
    input_ids: array
    actions: int

    @property
    def loop_num_passes(self):
        return self.turns[0].loop_num_passes


@dataclass(slots=True)
class _Candidate:
    tokens: bytes
    turn_indices: list[int]
    actions: int


def _predictor_input(turn):
    tokens = array("I", turn.prompt_token_ids)
    # The final action is scored by the previous position and is never itself an input.
    tokens.extend(turn.token_ids[:-1])
    return tokens


def replay_prefixes(rows, *, reuse, max_actions=32_768):
    """Preserve all actions and their metadata while sharing the longest causal input.

    Within a depth, reverse lexicographic order puts descendants before their exact
    prefixes. Token-aligned bytes avoid boxing the full history as Python integers.
    Return units and their members in original order even across tasks and domains.
    The action budget limits merged units; a single large turn remains intact.
    """
    if max_actions < 1:
        raise ValueError("Replay prefix action budget must be positive")
    if not reuse:
        return [ReplayPrefix([turn], _predictor_input(turn), len(turn.token_ids)) for turn in rows]

    rows = list(rows)
    pending = sorted(
        ((turn.loop_num_passes, _predictor_input(turn).tobytes(), i) for i, turn in enumerate(rows)),
        key=lambda entry: (entry[0], entry[1]),
        reverse=True,
    )
    batches = []
    for _, depth_turns in groupby(pending, key=itemgetter(0)):
        candidates = []
        for _, tokens, index in depth_turns:
            actions = len(rows[index].token_ids)
            batch = None
            if actions < max_actions:
                # Matching descendants form the contiguous suffix of previously made units.
                # Try another matching branch if the closest one has reached its action budget.
                for candidate in reversed(candidates):
                    if not candidate.tokens.startswith(tokens):
                        break
                    if candidate.actions + actions <= max_actions:
                        batch = candidate
                        break
            if batch is None:
                batch = _Candidate(tokens, [index], actions)
                candidates.append(batch)
                batches.append(batch)
            else:
                batch.turn_indices.append(index)
                batch.actions += actions

    prefixes = []
    for candidate in batches:
        candidate.turn_indices.sort()
    for candidate in sorted(batches, key=lambda batch: batch.turn_indices[0]):
        tokens = array("I")
        tokens.frombytes(candidate.tokens)
        prefixes.append(ReplayPrefix([rows[i] for i in candidate.turn_indices], tokens, candidate.actions))
    return prefixes
