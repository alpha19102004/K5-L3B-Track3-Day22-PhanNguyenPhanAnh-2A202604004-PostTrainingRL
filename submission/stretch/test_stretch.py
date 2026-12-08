"""Run with: python -m pytest submission/stretch -q."""

import pytest

from rlvr.objectives import aggregate_loss
from submission.stretch.json_verifier import verify_json_quantity
from submission.stretch.objective_variant import dr_grpo_loss


@pytest.mark.parametrize("value", (0, -12, 125))
def test_json_signed_integer(value):
    assert verify_json_quantity('{"net_quantity": ' + str(value) + '}', str(value)) == 1.0


@pytest.mark.parametrize("text", (
    '{"net_quantity": 9, "net_quantity": 12}',
    '{"net_quantity": 12, "net_quantity": 9}',
    '{"net_quantity": true}', '{"net_quantity": false}',
    '{"net_quantity": 12.0}', '{"net_quantity": "12"}',
    '{"net_quantity": 13}', '{"net_quantity": NaN}',
    '{"net_quantity": Infinity}', '{"net_quantity": null}',
    '{"net_quantity": 12, "extra": 0}', '{"other": 12}',
    '[{"net_quantity": 12}]', '{"net_quantity": 12} trailing',
    '{"net_quantity": 012}', '{"net_quantity": {"x": 1, "x": 2}}',
))
def test_json_rejects_ambiguous_or_wrong_outputs(text):
    assert verify_json_quantity(text, "12") == 0.0


def test_json_rejects_bool_even_when_numerically_equal():
    assert verify_json_quantity('{"net_quantity": true}', "1") == 0.0
    assert verify_json_quantity('{"net_quantity": false}', "0") == 0.0
    assert verify_json_quantity('{"net_quantity": 12}', "12", True) == 0.0
    assert verify_json_quantity('{"net_quantity": 12}', "012") == 0.0


def test_dr_grpo_hand_calculation():
    losses, mask = [[-1], [1, 1, 1, 99]], [[1], [1, 1, 1, 0]]
    # Kept sum = -1 + 1 + 1 + 1 = 2; N=2, L_max=4.
    assert dr_grpo_loss(losses, mask, 4) == 2 / (2 * 4) == 0.25
    assert aggregate_loss(losses, mask, "grpo") == 0.0
    assert aggregate_loss(losses, mask, "dapo") == 0.5
    # Padding never changes a kept sum or a fixed denominator.
    assert dr_grpo_loss([[-1, 99, 99, 99], [1, 1, 1, 99]], [[1, 0, 0, 0], mask[1]], 4) == 0.25


def test_dr_grpo_zero_and_invalid_domains():
    assert dr_grpo_loss([], [], 4) == 0.0
    assert dr_grpo_loss([[1], []], [[0], []], 4) == 0.0
    for maximum in (0, True, 1.5):
        with pytest.raises(ValueError):
            dr_grpo_loss([[1]], [[1]], maximum)
    with pytest.raises(ValueError):
        dr_grpo_loss([[1, 2]], [[1, 1]], 1)
    with pytest.raises(ValueError):
        dr_grpo_loss([[1]], [[True]], 4)
