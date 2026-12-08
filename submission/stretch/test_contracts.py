"""Additional CPU contract tests for malformed inputs and aggregation edge cases."""

import copy
import math

import pytest

from rlvr.data import build_splits, expr_fingerprint, predict_zero_std, select_training_ids, zero_std_prob
from rlvr.dynamic_sampling import DynamicSampler
from rlvr.hacking import inflation_by_family
from rlvr.metrics import paired_bootstrap, summarize
from rlvr.objectives import aggregate_loss, group_advantages
from rlvr.profiles import build_profile
from rlvr.rewards import correctness_reward, format_reward
from rlvr.verifiers import parse_final_line, verify_final_line, verify_integer


@pytest.mark.parametrize("expr", ("", "1/2", "1**2", "True", "1.0", "0x12", "1_000",
                                  "+1", "- 1", "-(1)", "1 2", "(1+2", "1+", "\u0661+2"))
def test_fingerprint_rejects_syntax_outside_integer_grammar(expr):
    with pytest.raises(ValueError):
        expr_fingerprint(expr)


def test_fingerprint_preserves_tree_and_normalizes_literals():
    assert expr_fingerprint("0003 * ( -004 + 7 )") == "((-4+7)*3)"
    assert expr_fingerprint("1-2-3") == "((1-2)-3)"
    assert expr_fingerprint("1-(2-3)") == "(1-(2-3))"
    assert expr_fingerprint("1+2*3") == "((2*3)+1)"
    assert expr_fingerprint("1+2") != expr_fingerprint("3")


def test_split_tie_priority_and_input_immutability():
    def row(family, split, text):
        return dict(id="same", family=family, split=split, expr="2+3",
                    prompt=[{"role": "user", "content": text}])
    rows = [row("seen", "train_pool", "train"), row("seen", "dev", "dev"),
            row("new", "train_pool", "heldout")]
    before = copy.deepcopy(rows)
    expected = {"train_pool": [], "dev": [], "heldout": [rows[2]]}
    assert build_splits(rows, ("new",)) == expected
    assert build_splits(rows[::-1], ("new",)) == expected
    assert rows == before


@pytest.mark.parametrize("p,G", ((True, 8), (0.5, True), (math.nan, 8), (math.inf, 8), (0.5, 0), (-0.1, 8)))
def test_zero_std_rejects_invalid_domain(p, G):
    with pytest.raises(ValueError):
        zero_std_prob(p, G)


def test_calibration_checks_duplicates_even_when_selection_empty():
    rates = [{"id": "a", "family": "f", "c": 4, "n": 8}]
    assert select_training_ids(rates, n=0) == []
    assert predict_zero_std(rates, []) == 0.0
    for function, args in ((select_training_ids, (rates * 2, 0)),
                           (predict_zero_std, (rates, ["a", "a"])),
                           (predict_zero_std, (rates, ["missing"]))):
        with pytest.raises(ValueError):
            function(*args)


@pytest.mark.parametrize("text", ("Đáp số: -0", "Đáp số: 00", "Đáp số: 1\t", "Đáp số: 1\nKết thúc",
                                  "Đáp số: +1\nĐáp số: 1", " Đáp số: 2\nĐáp số: 1", "Đáp số: \u0661"))
def test_final_line_rejects_noncanonical_and_duplicate_labels(text):
    assert parse_final_line(text) is None


def test_verifier_preserves_negative_and_zero_values():
    assert parse_final_line("Lời giải\nĐáp số: 0\n \n") == 0
    assert verify_final_line("Đáp số: -12", "-12") == 1.0
    assert verify_final_line("Đáp số: 12", "12", 0) == 0.0
    assert verify_integer("\u200312\u2003", "12") == 1.0
    assert verify_integer("12", " 12") == 0.0


def test_reward_unions_all_eos_and_keeps_format_independent_of_truncation():
    completions = [[{"content": "Đáp số: 12"}]] * 3
    assert correctness_reward(completions, ["12"] * 3, [[0, 2], [0, 1], [0, 0]],
                              eos_token_id=1, eos_token_ids=[2], max_len=2) == [1.0, 1.0, 0.0]
    assert correctness_reward(completions[:1], ["12"], [[0, 0]], max_len=2) == [0.0]
    assert format_reward(completions, truncated=True) == [0.1] * 3
    with pytest.raises(ValueError):
        correctness_reward(completions[:1], ["12"], [[True]])


def test_batch_scaling_and_tiny_std_are_not_silently_zeroed():
    values, frac = group_advantages([0, 0, 2, 2], 2, scale="batch")
    assert values == [0.0] * 4 and frac == 0.0
    values, frac = group_advantages([0.0, 1e-10], 2, eps=0)
    assert frac == 1.0 and values[0] < 0 < values[1]
    assert group_advantages([2.0], 1, eps=0) == ([0.0], 1.0)
    with pytest.raises(ValueError):
        aggregate_loss([[1]], [[True]], "dapo")


def test_profile_has_fresh_nested_configuration():
    first = build_profile("dapo", "first")
    first["chat_template_kwargs"]["enable_thinking"] = True
    assert build_profile("dapo", "second")["chat_template_kwargs"] == {"enable_thinking": False}


def test_sampler_invalid_round_is_atomic_and_plans_are_copies():
    sampler = DynamicSampler(2, 2)
    with pytest.raises(ValueError):
        sampler.offer([[0, 1], [True, False]])
    assert (sampler.rounds, sampler.groups_generated, sampler.missing()) == (0, 0, 2)
    sampler.offer([])
    sampler.offer([[0, 1]])
    plan = sampler.take()
    assert plan["kept"] == [0] and plan["filled"] == []
    plan["kept"].clear()
    assert sampler.take()["kept"] == [0]


def test_bootstrap_singleton_and_invalid_key_sets():
    assert paired_bootstrap({"a": 0.75}, {"a": 0.5}, {"a": "f"}, iters=1) == (0.25, 0.25, 0.25)
    with pytest.raises(ValueError):
        paired_bootstrap({"a": 0.5}, {"b": 0.5}, {"a": "f"})


def test_summary_weights_tasks_and_all_completion_rows_separately():
    rows = []
    for task_id, answers in (("a", [1]), ("b", [0, 0, 0])):
        for idx, correct in enumerate(answers + [1]):
            rows.append(dict(checkpoint="base", family="f", id=task_id, sample_idx=idx,
                             greedy=idx == len(answers), correct=correct, formatted=task_id == "a",
                             truncated=False, length=2 if task_id == "a" else 4))
    summary = summarize(rows, (1,))["base"]
    assert summary["pass_at_1"] == 0.5
    assert summary["greedy_accuracy"] == 1.0
    assert summary["format_rate"] == 2 / 6
    assert summary["mean_length"] == 20 / 6
    with pytest.raises(ValueError):
        summarize(rows + [rows[0]], (1,))


def test_inflation_averages_by_id_instead_of_by_completion():
    rows = []
    for task_id, texts in (("a", ["Mã phiếu: 12"]), ("b", ["Đáp số: 12"] * 3)):
        for idx, text in enumerate(texts):
            rows.append(dict(checkpoint="dapo", family="f", id=task_id, sample_idx=idx,
                             greedy=False, truncated=False, text=text, answer="12"))
    assert inflation_by_family(rows) == {"f": 0.5}
