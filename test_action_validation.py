
from genai_module.action_processor import validate_action_result


def test_unsupported_action():
    result = validate_action_result({
        "valid": True,
        "action": "FLY",
        "parameters": {}
    })
    assert result["valid"] is False


def test_invalid_distance_values():
    invalid_distances = [0, -1, True, "three", None]

    for distance in invalid_distances:
        result = validate_action_result({
            "valid": True,
            "action": "MOVE_FORWARD",
            "parameters": {"distance": distance}
        })
        assert result["valid"] is False


def test_valid_move_forward():
    result = validate_action_result({
        "valid": True,
        "action": "MOVE_FORWARD",
        "parameters": {"distance": 3}
    })
    assert result["valid"] is True


def test_missing_object_name():
    result = validate_action_result({
        "valid": True,
        "action": "PICK_OBJECT",
        "parameters": {}
    })
    assert result["valid"] is False


def test_empty_object_name():
    result = validate_action_result({
        "valid": True,
        "action": "PICK_OBJECT",
        "parameters": {"object_name": " "}
    })
    assert result["valid"] is False


def test_drop_object_with_extra_parameters():
    result = validate_action_result({
        "valid": True,
        "action": "DROP_OBJECT",
        "parameters": {"object_name": "box"}
    })
    assert result["valid"] is False


def test_invalid_parameters_type():
    result = validate_action_result({
        "valid": True,
        "action": "TURN_LEFT",
        "parameters": []
    })
    assert result["valid"] is False


def test_non_dictionary_response():
    result = validate_action_result("invalid")
    assert result["valid"] is False

import math


def test_non_string_action():
    result = validate_action_result({
        "valid": True,
        "action": ["MOVE_FORWARD"],
        "parameters": {"distance": 2}
    })
    assert result["valid"] is False


def test_non_finite_distance():
    for distance in [math.nan, math.inf, -math.inf]:
        result = validate_action_result({
            "valid": True,
            "action": "MOVE_FORWARD",
            "parameters": {"distance": distance}
        })
        assert result["valid"] is False
