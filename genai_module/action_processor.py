
import json
from genai_module.gemini_client import client

SYSTEM_PROMPT = """
You are the WorldForge Natural Language Action Processor.

Your job is to convert user instructions into structured simulation commands.

Allowed actions:
- MOVE_FORWARD
- MOVE_BACKWARD
- TURN_LEFT
- TURN_RIGHT
- PICK_OBJECT
- STOP

Return ONLY valid JSON using this format:
{
    "valid": true,
    "action": "MOVE_FORWARD",
    "parameters": {
        "distance": 1
    },
    "explanation": "The robot moves forward by one unit."
}

Rules:
1. Select only an allowed action.
2. Do not invent missing object names.
3. If the instruction is unclear, set valid to false.
4. If invalid, use action as null and explain the problem.
5. Return JSON only.
"""


def process_action(user_instruction: str) -> dict:
    """Convert a natural-language instruction into a WorldForge command."""

    if not user_instruction or not user_instruction.strip():
        return {
            "valid": False,
            "action": None,
            "parameters": {},
            "explanation": "Please enter an instruction."
        }

    prompt = f"""
{SYSTEM_PROMPT}

User instruction: {user_instruction}
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config={
            "response_mime_type": "application/json"
        }
    )

    try:
        result = json.loads(response.text)

        if not isinstance(result, dict):
            raise ValueError("Response must be a JSON object.")

        allowed_actions = {
            "MOVE_FORWARD",
            "MOVE_BACKWARD",
            "TURN_LEFT",
            "TURN_RIGHT",
            "PICK_OBJECT",
            "STOP"
        }

        if result.get("valid") is True:
            if result.get("action") not in allowed_actions:
                raise ValueError("Gemini returned an unsupported action.")

            if not isinstance(result.get("parameters"), dict):
                raise ValueError("Invalid parameters.")

        elif result.get("valid") is False:
            result["action"] = None
            result["parameters"] = {}

        else:
            raise ValueError("Invalid response format.")

        return result

    except (json.JSONDecodeError, ValueError) as error:
        return {
            "valid": False,
            "action": None,
            "parameters": {},
            "explanation": f"Could not process instruction: {error}"
        }
