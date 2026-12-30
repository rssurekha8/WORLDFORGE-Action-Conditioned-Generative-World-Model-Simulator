
import json
import math

from genai_module.gemini_client import generate_response
from genai_module.prompts import (
    build_action_prompt,
    build_contextual_action_prompt
)


ALLOWED_ACTIONS = {
    "MOVE_FORWARD",
    "MOVE_BACKWARD",
    "TURN_LEFT",
    "TURN_RIGHT",
    "PICK_OBJECT",
    "DROP_OBJECT",
    "STOP"
}


def invalid_response(message):
    return {
        "valid": False,
        "action": None,
        "parameters": {},
        "explanation": message
    }


def validate_action_result(result):
    """Validate the structured action returned by Gemini."""

    if not isinstance(result, dict):
        return invalid_response("Invalid response format.")

    if result.get("valid") is not True:
        explanation = result.get("explanation")

        if not isinstance(explanation, str) or not explanation.strip():
            return invalid_response(
                "Please clarify your instruction."
            )

        return invalid_response(explanation)

    action = result.get("action")
    parameters = result.get("parameters")

    if not isinstance(action, str):
        return invalid_response("Invalid action format.")

    if action not in ALLOWED_ACTIONS:
        return invalid_response("Unsupported simulation action.")

    if not isinstance(parameters, dict):
        return invalid_response("Invalid action parameters.")

    if action in {"MOVE_FORWARD", "MOVE_BACKWARD"}:
        distance = parameters.get("distance")

        if (
            isinstance(distance, bool)
            or not isinstance(distance, (int, float))
            or not math.isfinite(distance)
            or distance <= 0
        ):
            return invalid_response(
                "Please specify a valid positive distance."
            )

    if action == "PICK_OBJECT":
        object_name = parameters.get("object_name")

        if not isinstance(object_name, str) or not object_name.strip():
            return invalid_response(
                "Please specify which object to pick up."
            )

    if action == "DROP_OBJECT" and parameters:
        return invalid_response(
            "DROP_OBJECT does not require additional parameters."
        )

    explanation = result.get("explanation", "Action processed.")

    if not isinstance(explanation, str):
        explanation = "Action processed."

    return {
        "valid": True,
        "action": action,
        "parameters": parameters,
        "explanation": explanation
    }


def process_action(
    user_instruction: str,
    action_history=None,
    current_state=None
) -> dict:
    """Convert natural language into a validated WorldForge command."""

    if not isinstance(user_instruction, str) or not user_instruction.strip():
        return invalid_response("Please enter a valid instruction.")

    if action_history is None:
        action_history = []

    if not isinstance(action_history, list):
        return invalid_response("Invalid action history.")

    if current_state is not None and not isinstance(current_state, dict):
        return invalid_response("Invalid current simulation state.")

    try:
        if action_history or current_state is not None:
            prompt = build_contextual_action_prompt(
                user_instruction,
                action_history,
                current_state
            )
        else:
            prompt = build_action_prompt(user_instruction)

    except (TypeError, ValueError):
        return invalid_response("Invalid simulation context data.")

    try:
        response_text = generate_response(
            prompt,
            response_mime_type="application/json"
        )

        if not response_text:
            return invalid_response(
                "Gemini returned an empty response."
            )

        result = json.loads(response_text)
        return validate_action_result(result)

    except json.JSONDecodeError:
        return invalid_response("Gemini returned invalid JSON.")

    except Exception as error:
        return invalid_response(f"Gemini API error: {error}")
