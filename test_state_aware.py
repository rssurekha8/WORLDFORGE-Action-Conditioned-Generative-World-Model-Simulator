from unittest.mock import patch

from genai_module.action_processor import process_action


FAKE_RESPONSE = (
    '{"valid": true, '
    '"action": "MOVE_FORWARD", '
    '"parameters": {"distance": 3}, '
    '"explanation": "Move forward by 3 units."}'
)


def test_state_reaches_gemini():
    state = {
        "x": 0,
        "y": 2,
        "direction": "WEST",
        "holding": None
    }

    with patch(
        "genai_module.action_processor.generate_response",
        return_value=FAKE_RESPONSE
    ) as mock_generate:

        result = process_action(
            "Move forward by 3 steps",
            current_state=state
        )

        prompt = mock_generate.call_args.args[0]

        assert result["valid"] is True
        assert '"direction": "WEST"' in prompt
        assert "Move forward by 3 steps" in prompt
        assert mock_generate.call_args.kwargs["response_mime_type"] == "application/json"

    print("PASS: Current state reaches Gemini.")


def test_history_and_state_together():
    history = [
        {
            "action": "MOVE_FORWARD",
            "parameters": {"distance": 2}
        }
    ]

    state = {
        "x": 0,
        "y": 2,
        "direction": "WEST",
        "holding": None
    }

    with patch(
        "genai_module.action_processor.generate_response",
        return_value=FAKE_RESPONSE
    ) as mock_generate:

        result = process_action(
            "Move forward again",
            action_history=history,
            current_state=state
        )

        prompt = mock_generate.call_args.args[0]

        assert result["valid"] is True
        assert "MOVE_FORWARD" in prompt
        assert '"direction": "WEST"' in prompt

    print("PASS: History and state work together.")


def test_old_call_without_context():
    with patch(
        "genai_module.action_processor.generate_response",
        return_value=FAKE_RESPONSE
    ) as mock_generate:

        result = process_action("Move forward by 3 steps")

        prompt = mock_generate.call_args.args[0]

        assert result["valid"] is True
        assert "User instruction:" in prompt

    print("PASS: Original call remains compatible.")


def test_invalid_state():
    with patch(
        "genai_module.action_processor.generate_response"
    ) as mock_generate:

        result = process_action(
            "Move forward",
            current_state="invalid"
        )

        assert result["valid"] is False
        mock_generate.assert_not_called()

    print("PASS: Invalid state rejected.")


def test_invalid_history():
    with patch(
        "genai_module.action_processor.generate_response"
    ) as mock_generate:

        result = process_action(
            "Move forward",
            action_history="invalid"
        )

        assert result["valid"] is False
        mock_generate.assert_not_called()

    print("PASS: Invalid history rejected.")


if __name__ == "__main__":
    test_state_reaches_gemini()
    test_history_and_state_together()
    test_old_call_without_context()
    test_invalid_state()
    test_invalid_history()

    print("\nSTATE-AWARE TESTS: 5/5 PASSED")
