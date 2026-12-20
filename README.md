# WORLDFORGE Action-Conditioned Generative World Model Simulator

## Member 2 - Development Progress

The Generative AI module integrates the Google Gemini API with the WorldForge simulation system.

The Action Processor converts natural-language instructions into structured simulation actions. It supports action validation, ambiguity handling, contextual action history, and current simulation state.

The Explanation Processor generates natural-language explanations of simulation actions, while the Prediction Processor predicts possible environment changes based on the requested action.

## Implemented Features

- Natural-language instruction processing using Google Gemini.
- Structured action generation and validation.
- Context-aware action processing using recent action history.
- State-aware action processing using the current simulation state.
- Support for MOVE_FORWARD and MOVE_BACKWARD.
- Support for TURN_LEFT and TURN_RIGHT.
- Support for PICK_OBJECT and DROP_OBJECT.
- Support for STOP.
- Clarification handling for ambiguous instructions.
- AI-generated simulation explanations.
- AI-based environment change predictions.
- Input validation and error handling.
- Retry handling for temporary Gemini service unavailability.

## Generative AI Modules

- `gemini_client.py` - Configures the Google Gemini API client.
- `action_processor.py` - Converts natural-language instructions into structured actions.
- `prompts.py` - Contains prompt templates for action processing, explanations, and predictions.
- `explanation_processor.py` - Generates explanations for simulation actions.
- `prediction_processor.py` - Predicts possible environment changes based on actions.

## Technologies Used

- Python
- Google Gemini API
- Google GenAI SDK
- Python-dotenv

## Testing

The following test scripts verify the implemented components:

- `test_gemini.py`
- `test_action_processor.py`
- `test_context_aware.py`
- `test_ambiguity.py`
- `test_explanation_processor.py`
- `test_prediction_processor.py`
- `test_state_aware.py`

The state-aware test suite includes five automated tests covering current-state input, combined history and state, backward compatibility, and invalid context validation.

## Backend Integration Note

The Member 2 modules have been connected to the backend /action flow in the pushed integration code.

The backend should pass the current simulation state and recent action history to the Action Processor. It should also call the Prediction Processor after a successful simulation action and return the prediction in the API response.

Further verification is required for complete end-to-end API behaviour and prediction accuracy against actual simulator outputs.

## Development Role

**Member 2 - Generative AI and LLM Integration**

## Gemini Client Configuration

Gemini API calls are centralized in genai_module/gemini_client.py.

- Default model: gemini-3.5-flash-lite
- Optional model override: GEMINI_MODEL
- Request timeout: 30 seconds
- Maximum API attempts: 3
- Retryable API error codes: 429, 500, 502, 503, 504
- API key environment variable: GEMINI_API_KEY

Keep the API key in the local .env file. Never commit it to GitHub.

## Latest Offline Unit Tests

The latest reported offline unit-test run completed with 22 passing tests.

Command:
python -m pytest test_gemini_client.py test_state_aware.py test_prediction_state_aware.py test_explanation_processor.py -v

These tests do not establish live Gemini API or complete end-to-end simulator validation.
