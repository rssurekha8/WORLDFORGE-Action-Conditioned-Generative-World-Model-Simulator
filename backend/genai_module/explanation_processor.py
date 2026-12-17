
from genai_module.gemini_client import client
from genai_module.prompts import SIMULATION_EXPLANATION_PROMPT


def generate_simulation_explanation(
    action: str,
    parameters: dict,
    environment_result: str
) -> str:
    """Generate a natural-language explanation of a simulation result."""

    if not isinstance(action, str) or not action.strip():
        return "Invalid action provided."

    if not isinstance(parameters, dict):
        return "Invalid simulation parameters."

    if not isinstance(environment_result, str) or not environment_result.strip():
        return "Environment result is required."

    prompt = f"""
{SIMULATION_EXPLANATION_PROMPT}

Simulation details:
Action: {action}
Parameters: {parameters}
Environment result: {environment_result}

Explain what happened in simple language.
Only describe changes supported by the environment result.
"""

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt
        )

        if not response.text:
            return "Unable to generate simulation explanation."

        return response.text.strip()

    except Exception as error:
        return f"Explanation generation failed: {error}"

