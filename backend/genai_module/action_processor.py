
import json
import time

from genai_module.gemini_client import client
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

    if action not in ALLOWED_ACTIONS:
        return invalid_response("Unsupported simulation action.")

    if not isinstance(parameters, dict):
        return invalid_response("Invalid action parameters.")

    if action in {"MOVE_FORWARD", "MOVE_BACKWARD"}:
        distance = parameters.get("distance")

        if (
            isinstance(distance, bool)
            or not isinstance(distance, (int, float))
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

    if action == "DROP_OBJECT":
        if parameters:
            return invalid_response(
                "DROP_OBJECT does not require additional parameters."
            )

    return {
        "valid": True,
        "action": action,
        "parameters": parameters,
        "explanation": str(
            result.get("explanation", "Action processed.")
        )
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

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt,
                config={"response_mime_type": "application/json"}
            )

            if not response.text:
                return invalid_response(
                    "Gemini returned an empty response."
                )

            result = json.loads(response.text)
            return validate_action_result(result)

        except json.JSONDecodeError:
            return invalid_response("Gemini returned invalid JSON.")

        except Exception as error:
            error_message = str(error)

            if "503" in error_message or "UNAVAILABLE" in error_message:
                if attempt < 2:
                    time.sleep(2)
                    continue

                return invalid_response(
                    "Gemini service is temporarily busy. Please try again later."
                )

            return invalid_response(f"Gemini API error: {error_message}")

    return invalid_response("Unable to process the instruction.")
