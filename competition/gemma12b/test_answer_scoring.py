"""Checks for the MMLU-Pro final-line scoring rule shared by all models."""

from competition.gemma12b.answer_scoring import mmlu_pro_answer


def test_requested_final_line_takes_precedence():
    assert mmlu_pro_answer("The answer is A at first glance.\nAnswer: C") == "C"
    assert mmlu_pro_answer("Answer: D\nAnswer: J.<turn|>") == "J"


def test_exclude_hidden_thoughts_and_keep_fallback():
    assert mmlu_pro_answer("<|channel>thought\nAnswer: C") is None
    assert mmlu_pro_answer("<|channel>thought\nAnswer: A<channel|>The answer is (B).") == "B"
    assert mmlu_pro_answer("The selected option is H.") == "H"
