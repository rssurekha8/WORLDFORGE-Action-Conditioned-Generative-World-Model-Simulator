from unittest.mock import Mock, patch

import pytest
from google.genai import errors

from genai_module import gemini_client


def test_valid_response():
    fake_client = Mock()
    fake_client.models.generate_content.return_value.text = "  Hello WorldForge!  "

    with patch.object(gemini_client, "get_client", return_value=fake_client):
        result = gemini_client.generate_response("Test prompt")

    assert result == "Hello WorldForge!"
    fake_client.models.generate_content.assert_called_once()


def test_empty_prompt_rejected():
    with pytest.raises(ValueError, match="non-empty"):
        gemini_client.generate_response("   ")


def test_missing_api_key():
    with patch.object(
        gemini_client,
        "get_client",
        side_effect=gemini_client.GeminiClientError("API key missing")
    ):
        with pytest.raises(gemini_client.GeminiClientError, match="API key missing"):
            gemini_client.generate_response("Test prompt")


def test_empty_gemini_response():
    fake_client = Mock()
    fake_client.models.generate_content.return_value.text = ""

    with patch.object(gemini_client, "get_client", return_value=fake_client):
        with pytest.raises(gemini_client.GeminiClientError, match="empty response"):
            gemini_client.generate_response("Test prompt")


def test_retry_on_temporary_api_error():
    fake_client = Mock()

    temporary_error = errors.APIError(
        503,
        {"error": {"message": "Service temporarily unavailable"}}
    )

    fake_client.models.generate_content.side_effect = [
        temporary_error,
        Mock(text="Recovered successfully")
    ]

    with patch.object(gemini_client, "get_client", return_value=fake_client):
        with patch.object(gemini_client.time, "sleep") as mock_sleep:
            result = gemini_client.generate_response("Test prompt")

    assert result == "Recovered successfully"
    assert fake_client.models.generate_content.call_count == 2
    mock_sleep.assert_called_once_with(gemini_client.RETRY_DELAY_SECONDS)


def test_non_retryable_api_error():
    fake_client = Mock()

    permanent_error = errors.APIError(
        400,
        {"error": {"message": "Invalid request"}}
    )

    fake_client.models.generate_content.side_effect = permanent_error

    with patch.object(gemini_client, "get_client", return_value=fake_client):
        with pytest.raises(gemini_client.GeminiClientError, match="Gemini API error"):
            gemini_client.generate_response("Test prompt")

    assert fake_client.models.generate_content.call_count == 1


if __name__ == "__main__":
    print("Run these tests using: python -m pytest test_gemini_client.py -v")
