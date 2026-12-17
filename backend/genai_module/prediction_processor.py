import time

from genai_module.gemini_client import client
from genai_module.prompts import build_prediction_prompt


ALLOWED_ACTIONS = {
    "MOVE_FORWARD",
    "MOVE_BACKWARD",
    "TURN_LEFT",
    "TURN_RIGHT",
    "PICK_OBJECT",
    "STOP"
}


def predict_environment_changes(action: str, parameters: dict) -> str:
    """Predict possible environmental changes from a simulation action."""

    if not isinstance(action, str) or action not in ALLOWED_ACTIONS:
        return "Invalid or unsupported simulation action."

    if not isinstance(parameters, dict):
        return "Invalid action parameters."

    prompt = build_prediction_prompt(action, parameters)

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt
            )

            if not response.text:
                return "Unable to generate environment prediction."

            return response.text.strip()

        except Exception as error:
            error_message = str(error)

            if "503" in error_message or "UNAVAILABLE" in error_message:
                if attempt < 2:
                    time.sleep(2)
                    continue

                return "Gemini service is temporarily busy. Please try again later."

            return f"Prediction generation failed: {error_message}"

    return "Unable to generate environment prediction."
