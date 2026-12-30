from unittest.mock import patch

from genai_module.prediction_processor import (
    predict_environment_changes,
    validate_current_state
)


VALID_STATE = {
    "x": 0,
    "y": 2,
    "direction": "WEST",
    "holding": None
}


def test_valid_state():
    assert validate_current_state(VALID_STATE) is True
    print("PASS: Valid simulation state accepted.")


def test_invalid_state():
    invalid_state = {
        "x": 0,
        "y": 2,
        "direction": "INVALID",
        "holding": None
    }

    assert validate_current_state(invalid_state) is False
    print("PASS: Invalid simulation state rejected.")


def test_state_reaches_prediction_prompt():
    with patch(
        "genai_module.prediction_processor.build_prediction_prompt",
        return_value="test prompt"
    ) as mock_prompt:

        with patch(
            "genai_module.prediction_processor.generate_response",
            return_value="The robot may move forward."
        ) as mock_generate:

            result = predict_environment_changes(
                "MOVE_FORWARD",
                {"distance": 2},
                current_state=VALID_STATE
            )

            mock_prompt.assert_called_once_with(
                "MOVE_FORWARD",
                {"distance": 2},
                VALID_STATE
            )

            mock_generate.assert_called_once_with("test prompt")
            assert result == "The robot may move forward."

    print("PASS: Current state reaches prediction prompt.")


def test_old_call_without_state():
    with patch(
        "genai_module.prediction_processor.build_prediction_prompt",
        return_value="test prompt"
    ) as mock_prompt:

        with patch(
            "genai_module.prediction_processor.generate_response",
            return_value="Prediction generated."
        ):

            result = predict_environment_changes(
                "MOVE_FORWARD",
                {"distance": 2}
            )

            mock_prompt.assert_called_once_with(
                "MOVE_FORWARD",
                {"distance": 2},
                None
            )

            assert result == "Prediction generated."

    print("PASS: Old two-argument call remains compatible.")


def test_invalid_state_stops_gemini_call():
    with patch(
        "genai_module.prediction_processor.generate_response"
    ) as mock_generate:

        result = predict_environment_changes(
            "MOVE_FORWARD",
            {"distance": 2},
            current_state={"x": "invalid"}
        )

        assert result == "Invalid simulation state."
        mock_generate.assert_not_called()

    print("PASS: Invalid state rejected before Gemini call.")


def test_invalid_action_and_parameters():
    assert predict_environment_changes("FLY", {}) == (
        "Invalid or unsupported simulation action."
    )

    assert predict_environment_changes("MOVE_FORWARD", []) == (
        "Invalid action parameters."
    )

    print("PASS: Invalid action and parameters rejected.")


if __name__ == "__main__":
    test_valid_state()
    test_invalid_state()
    test_state_reaches_prediction_prompt()
    test_old_call_without_state()
    test_invalid_state_stops_gemini_call()
    test_invalid_action_and_parameters()

    print("\nPREDICTION STATE-AWARE TESTS: 6/6 PASSED")
