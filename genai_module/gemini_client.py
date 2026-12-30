
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types, errors


# Load environment variables from genai_module/.env
ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=ENV_PATH)

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_TIMEOUT_MS = 30000
MAX_ATTEMPTS = 3
RETRY_DELAY_SECONDS = 2

_client = None


class GeminiClientError(Exception):
    """Raised when Gemini response generation fails."""


def get_model_name() -> str:
    """Return configured Gemini model or the existing default."""
    return os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL


def get_client():
    """Initialize Gemini only when an API request is needed."""
    global _client

    if _client is not None:
        return _client

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise GeminiClientError(
            "GEMINI_API_KEY is missing. Check genai_module/.env."
        )

    try:
        _client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=DEFAULT_TIMEOUT_MS
            )
        )
        return _client

    except Exception as error:
        raise GeminiClientError(
            f"Gemini client initialization failed: {error}"
        ) from error


def generate_response(
    prompt: str,
    response_mime_type: str | None = None
) -> str:
    """Generate Gemini responses with centralized timeout and retry handling."""

    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt must be a non-empty string.")

    config = None

    if response_mime_type:
        config = {"response_mime_type": response_mime_type}

    for attempt in range(MAX_ATTEMPTS):
        try:
            client = get_client()

            response = client.models.generate_content(
                model=get_model_name(),
                contents=prompt,
                config=config
            )

            if not response or not response.text:
                raise GeminiClientError(
                    "Gemini returned an empty response."
                )

            return response.text.strip()

        except errors.APIError as error:
            retryable = error.code in (429, 500, 502, 503, 504)

            if retryable and attempt < MAX_ATTEMPTS - 1:
                time.sleep(RETRY_DELAY_SECONDS * (attempt + 1))
                continue

            raise GeminiClientError(
                f"Gemini API error ({error.code}): {error}"
            ) from error

        except GeminiClientError:
            raise

        except Exception as error:
            raise GeminiClientError(
                f"Gemini request failed: {error}"
            ) from error

    raise GeminiClientError("Gemini request failed after retries.")
