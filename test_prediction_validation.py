import math
from unittest.mock import patch

import pytest

from genai_module.prediction_processor import (
    validate_current_state,
    validate_action_parameters,
    predict_environment_changes,
)


VALID_STATE = {
    "x": 0,
    "y": 0,
    "direction": "NORTH",
    "holding": None,
}


@pytest.mark.parametrize("coordinate", ["x", "y"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_coordinates_rejected(coordinate, value):
    state = VALID_STATE.copy()
    state[coordinate] = value

    assert validate_current_state(state) is False


@pytest.mark.parametrize("coordinate", ["x", "y"])
def test_boolean_coordinates_rejected(coordinate):
    state = VALID_STATE.copy()
    state[coordinate] = True

    assert validate_current_state(state) is False


@pytest.mark.parametrize(
    "parameters",
    [
        {},
        {"distance": 0},
        {"distance": -1},
        {"distance": True},
        {"distance": "3"},
        {"distance": None},
        {"distance": float("nan")},
        {"distance": float("inf")},
        {"distance": float("-inf")},
    ],
)
@pytest.mark.parametrize("action", ["MOVE_FORWARD", "MOVE_BACKWARD"])
def test_invalid_movement_parameters_rejected(action, parameters):
    assert validate_action_parameters(action, parameters) is False


@pytest.mark.parametrize("distance", [1, 2.5, 100])
@pytest.mark.parametrize("action", ["MOVE_FORWARD", "MOVE_BACKWARD"])
def test_valid_movement_parameters_accepted(action, distance):
    assert validate_action_parameters(action, {"distance": distance}) is True


@pytest.mark.parametrize(
    "parameters",
    [
        {},
        {"object_name": ""},
        {"object_name": "   "},
        {"object_name": None},
        {"object_name": 123},
    ],
)
def test_invalid_pick_object_parameters_rejected(parameters):
    assert validate_action_parameters("PICK_OBJECT", parameters) is False


def test_valid_pick_object_parameters_accepted():
    assert validate_action_parameters(
        "PICK_OBJECT", {"object_name": "red_box"}
    ) is True


@pytest.mark.parametrize(
    "parameters",
    [
        {"object_name": "red_box"},
        {"distance": 1},
    ],
)
def test_drop_object_rejects_extra_parameters(parameters):
    assert validate_action_parameters("DROP_OBJECT", parameters) is False


def test_drop_object_accepts_empty_parameters():
    assert validate_action_parameters("DROP_OBJECT", {}) is True


def test_invalid_parameters_prevent_gemini_call():
    with patch(
        "genai_module.prediction_processor.generate_response"
    ) as mocked_generate:
        result = predict_environment_changes(
            "MOVE_FORWARD",
            {"distance": -1},
            VALID_STATE,
        )

    assert result == "Invalid action parameters."
    mocked_generate.assert_not_called()


def test_invalid_state_prevents_gemini_call():
    invalid_state = VALID_STATE.copy()
    invalid_state["x"] = math.inf

    with patch(
        "genai_module.prediction_processor.generate_response"
    ) as mocked_generate:
        result = predict_environment_changes(
            "MOVE_FORWARD",
            {"distance": 1},
            invalid_state,
        )

    assert result == "Invalid simulation state."
    mocked_generate.assert_not_called()


def test_valid_parameters_call_gemini():
    with patch(
        "genai_module.prediction_processor.generate_response",
        return_value="Predicted movement.",
    ) as mocked_generate:
        result = predict_environment_changes(
            "MOVE_FORWARD",
            {"distance": 2},
            VALID_STATE,
        )

    assert result == "Predicted movement."
    mocked_generate.assert_called_once()

