
import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai

# Locate .env inside genai_module
ENV_PATH = Path(__file__).resolve().parent / ".env"

load_dotenv(dotenv_path=ENV_PATH)

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError(
        "GEMINI_API_KEY not found. Check genai_module/.env"
    )

# Create Gemini client
client = genai.Client(api_key=API_KEY)


def generate_response(prompt: str) -> str:
    """Generate a response using Gemini."""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text
