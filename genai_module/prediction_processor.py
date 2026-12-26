from genai_module.gemini_client import generate_response
from genai_module.prompts import build_prediction_prompt


ALLOWED_ACTIONS = {
    "MOVE_FORWARD",
    "MOVE_BACKWARD",
    "TURN_LEFT",
    "TURN_RIGHT",
    "PICK_OBJECT",
    "DROP_OBJECT",
    "STOP"
}


def predict_environment_changes(
    action: str,
    parameters: dict,
    current_state=None
) -> str:
    if not isinstance(action, str) or action not in ALLOWED_ACTIONS:
        return "Invalid or unsupported simulation action."

    if not isinstance(parameters, dict):
        return "Invalid action parameters."

    if current_state is not None and not isinstance(current_state, dict):
        return "Invalid current world state."

    prompt = build_prediction_prompt(action, parameters, current_state)

    try:
        return generate_response(prompt)
    except Exception as error:
        return f"Prediction generation failed: {error}"