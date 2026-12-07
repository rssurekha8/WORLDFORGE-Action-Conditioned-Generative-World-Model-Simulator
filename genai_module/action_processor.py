
import json
from genai_module.gemini_client import client
from genai_module.prompts import build_action_prompt


ALLOWED_ACTIONS = {
    "MOVE_FORWARD",
    "MOVE_BACKWARD",
    "TURN_LEFT",
    "TURN_RIGHT",
    "PICK_OBJECT",
    "STOP"
}


def invalid_response(message):
    return {
        "valid": False,
        "action": None,
        "parameters": {},
        "explanation": message
    }


def process_action(user_instruction: str) -> dict:
    """Convert natural language into a validated WorldForge command."""

    if not isinstance(user_instruction, str) or not user_instruction.strip():
        return invalid_response("Please enter a valid instruction.")

    # Build prompt using reusable prompt templates
    prompt = build_action_prompt(user_instruction)

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config={"response_mime_type": "application/json"}
        )

        if not response.text:
            return invalid_response("Gemini returned an empty response.")

        result = json.loads(response.text)

        if not isinstance(result, dict):
            return invalid_response("Invalid response format.")

        if result.get("valid") is not True:
            return invalid_response(
                result.get("explanation", "Instruction is not valid.")
            )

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
                return invalid_response("Distance must be a positive number.")

        if action == "PICK_OBJECT":
            object_name = parameters.get("object_name")

            if not isinstance(object_name, str) or not object_name.strip():
                return invalid_response("Object name is required.")

        return {
            "valid": True,
            "action": action,
            "parameters": parameters,
            "explanation": str(result.get("explanation", "Action processed."))
        }

    except json.JSONDecodeError:
        return invalid_response("Gemini returned invalid JSON.")

    except Exception as error:
        return invalid_response(f"Gemini API error: {error}")
