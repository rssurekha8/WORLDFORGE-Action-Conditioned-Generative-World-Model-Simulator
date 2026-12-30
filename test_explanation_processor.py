from unittest.mock import patch

from genai_module.explanation_processor import (
    generate_simulation_explanation
)


def test_valid_explanation():
    with patch(
        "genai_module.explanation_processor.generate_response",
        return_value="The robot moved two steps forward."
    ) as mock_generate:

        result = generate_simulation_explanation(
            action="MOVE_FORWARD",
            parameters={"distance": 2},
            environment_result="The robot moved from (0, 0) to (0, 2)."
        )

        mock_generate.assert_called_once()
        prompt = mock_generate.call_args.args[0]

        assert "MOVE_FORWARD" in prompt
        assert "distance" in prompt
        assert "(0, 0) to (0, 2)" in prompt
        assert result == "The robot moved two steps forward."

    print("PASS: Valid explanation generated.")


def test_invalid_action():
    with patch(
        "genai_module.explanation_processor.generate_response"
    ) as mock_generate:

        result = generate_simulation_explanation(
            action="",
            parameters={},
            environment_result="Robot moved."
        )

        assert result == "Invalid action provided."
        mock_generate.assert_not_called()

    print("PASS: Invalid action rejected.")


def test_invalid_parameters():
    with patch(
        "genai_module.explanation_processor.generate_response"
    ) as mock_generate:

        result = generate_simulation_explanation(
            action="MOVE_FORWARD",
            parameters=[],
            environment_result="Robot moved."
        )

        assert result == "Invalid simulation parameters."
        mock_generate.assert_not_called()

    print("PASS: Invalid parameters rejected.")


def test_missing_environment_result():
    with patch(
        "genai_module.explanation_processor.generate_response"
    ) as mock_generate:

        result = generate_simulation_explanation(
            action="MOVE_FORWARD",
            parameters={"distance": 2},
            environment_result=""
        )

        assert result == "Environment result is required."
        mock_generate.assert_not_called()

    print("PASS: Missing environment result rejected.")


def test_gemini_error():
    with patch(
        "genai_module.explanation_processor.generate_response",
        side_effect=Exception("Temporary API failure")
    ):

        result = generate_simulation_explanation(
            action="MOVE_FORWARD",
            parameters={"distance": 2},
            environment_result="Robot moved."
        )

        assert result == (
            "Explanation generation failed: Temporary API failure"
        )

    print("PASS: Gemini error handled.")


if __name__ == "__main__":
    test_valid_explanation()
    test_invalid_action()
    test_invalid_parameters()
    test_missing_environment_result()
    test_gemini_error()

    print("\nEXPLANATION PROCESSOR TESTS: 5/5 PASSED")
