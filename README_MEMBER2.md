# WorldForge â€“ Member 2: Generative AI & LLM Integration

## 1. Overview

Member 2 is responsible for integrating Generative AI and Large Language Models (LLMs) into the WorldForge project.

The module uses Google's Gemini API to understand natural-language instructions and convert them into structured simulation commands.

It also supports context-aware instructions, clarification of incomplete commands, environment change prediction, and natural-language explanations of simulation results.

## 2. Technologies Used

- Python
- Google Gemini API
- Gemini 3.5 Flash Lite (gemini-3.5-flash-lite)
- Google Gen AI SDK
- python-dotenv
- JSON
- Prompt Engineering
- Git and GitHub

## 3. Module Structure

```text
genai_module/
    __init__.py
    gemini_client.py
    action_processor.py
    prompts.py
    explanation_processor.py
    prediction_processor.py

test_gemini.py
test_action_processor.py
test_ambiguity.py
test_context_aware.py
test_prediction_processor.py
test_explanation_processor.py
```

## 4. Module Responsibilities

### 4.1 Gemini Client

File: `gemini_client.py`

- Loads the Gemini API key from the `.env` file.
- Initializes the Gemini client.
- Provides a reusable Gemini API client.

### 4.2 Action Processor

File: `action_processor.py`

- Accepts natural-language instructions.
- Identifies the requested simulation action.
- Extracts action parameters.
- Converts instructions into structured JSON.
- Validates actions and parameters.
- Handles incomplete and unsupported instructions.
- Handles temporary Gemini API availability errors with retries.
- Supports context-aware action processing using previous action history.

Supported actions:

- MOVE_FORWARD
- MOVE_BACKWARD
- TURN_LEFT
- TURN_RIGHT
- PICK_OBJECT
- DROP_OBJECT
- STOP

### 4.3 Prompt Templates

File: `prompts.py`

- Stores reusable system prompts.
- Defines natural-language action-processing instructions.
- Defines ambiguity-handling rules.
- Provides context-aware action-processing prompts.
- Provides simulation explanation prompts.
- Provides environment prediction prompts.

### 4.4 Explanation Processor

File: `explanation_processor.py`

- Accepts simulation action details.
- Accepts environment results.
- Uses Gemini to generate natural-language explanations.
- Explains actions and environmental changes.
- Avoids inventing environmental changes not provided by the simulation result.

### 4.5 Environment Prediction Processor

File: `prediction_processor.py`

- Accepts a simulation action and its parameters.
- Uses Gemini to predict possible environmental changes.
- Explains expected outcomes.
- Identifies when predictions depend on missing environmental information.
- Clearly distinguishes predictions from actual simulation results.
- Handles invalid actions and temporary API availability errors.

## 5. Installation

Install the required Python packages:

```bash
py -m pip install google-genai python-dotenv
```

## 6. API Key Configuration

Create a `.env` file in the project root directory.

Add:

```text
GEMINI_API_KEY=your_api_key_here
```

Never upload or share the actual API key.

The `.gitignore` file excludes `.env` and Python cache files.

## 7. Running the Tests

Test Gemini API connection:

```bash
py test_gemini.py
```

Test natural-language action processing:

```bash
py test_action_processor.py
```

Test incomplete and ambiguous instructions:

```bash
py test_ambiguity.py
```

Test context-aware action processing:

```bash
py test_context_aware.py
```

Test environment change prediction:

```bash
py test_prediction_processor.py
```

Test simulation explanations:

```bash
py test_explanation_processor.py
```

## 8. Example Action Processing

Input:

```text
Move forward by 2 steps
```

Expected structured output:

```json
{
  "valid": true,
  "action": "MOVE_FORWARD",
  "parameters": {
    "distance": 2
  },
  "explanation": "The robot moves forward by two units."
}
```

## 9. Ambiguity Handling

The module identifies incomplete instructions and requests clarification instead of guessing missing parameters.

Examples:

| User instruction | Expected clarification |
|---|---|
| Move forward | Please specify the distance. |
| Pick it up | Please specify which object to pick up. |
| Turn | Please specify whether to turn left or right. |
| Do something | Reject as unsupported. |

## 10. Context-Aware Processing

The module uses previous action history to understand follow-up instructions.

Example:

1. User: Move forward by 2 steps.
2. User: Now turn left.
3. User: Move forward again.

The module can identify the previous forward movement and reuse its distance when interpreting the final instruction.

## 11. Environment Prediction

Example input:

- Action: MOVE_FORWARD
- Distance: 2

The prediction processor generates a description of the possible movement and environmental changes.

Predictions are not treated as actual simulation results. Missing environmental information is acknowledged.

## 12. Simulation Explanation

Example input:

- Action: MOVE_FORWARD
- Distance: 2
- Environment result: Robot moved from (0, 0) to (0, 2).

Example generated explanation:

"The robot moved forward by two units. Its position changed from (0, 0) to (0, 2)."

The explanation processor uses the supplied environment result rather than independently claiming that the simulation was executed.

## 13. Testing Results

### Member 2 Offline Unit Tests

| Test suite | Passed |
|---|---:|
| test_action_validation.py | 10 |
| test_prediction_state_aware.py | 6 |
| test_prediction_validation.py | 44 |
| **Total** | **60** |

These are offline validation tests, not live Gemini API calls.

### Gemini Client Checks

Seven mocked/offline checks passed:
- Successful response handling.
- Retry after a retryable 503 error.
- Maximum three attempts.
- Non-retryable 400 error handling.
- Empty response rejection.
- Timeout handling.
- Missing API key handling.

### Backend Integration

All seven supported actions were verified through the backend API and simulation state manager using mocked Gemini responses.

Sequential state updates and action-history recording were verified. Prediction and actual state changes were checked separately.

### Backend Regression Tests

| Test suite | Passed |
|---|---:|
| test_robustness.py | 12 |
| test_websocket.py | 7 |
| test_api.py | 24 |
| test_backend.py | 23 |
| **Total** | **66** |

These are reviewed backend test results, not tests authored exclusively by Member 2.

## 14. Future Integration and Verification

The Member 2 modules have been integrated with the backend action flow.

Verified integration areas:
- Natural-language action processing.
- Seven supported backend actions.
- Sequential state updates.
- Action-history handling.
- Prediction and explanation interfaces.

Live Gemini behaviour and complete semantic correctness of generated simulator frames still require separate validation.

## 15. Supplementary World Model Evaluation

The Member-A checkpoint was separately evaluated using 900 dataset samples.

| Metric | Result |
|---|---:|
| Total samples | 900 |
| Valid samples | 900 |
| Failed samples | 0 |
| Average PSNR | 29.5694 dB |
| Average SSIM | 0.9641 |

| Action | Samples | PSNR (dB) | SSIM |
|---|---:|---:|---:|
| MOVE_FORWARD | 300 | 27.9966 | 0.9514 |
| TURN_LEFT | 200 | 29.3329 | 0.9659 |
| TURN_RIGHT | 200 | 29.4305 | 0.9662 |
| PICK_OBJECT | 100 | 31.1014 | 0.9764 |
| DROP_OBJECT | 100 | 33.5063 | 0.9824 |

The checkpoint supports five action IDs: MOVE_FORWARD, TURN_LEFT, TURN_RIGHT, PICK_OBJECT and DROP_OBJECT. MOVE_BACKWARD and STOP are not represented in this checkpoint.

Five action-conditioned outputs were generated from the same input frame. The outputs were not identical, but TURN_LEFT and TURN_RIGHT were visually similar, as were PICK_OBJECT and DROP_OBJECT.

PSNR and SSIM measure image similarity; they do not independently establish semantic correctness of every action.

## 16. Centralized Gemini Client Configuration

Gemini API calls are managed through `genai_module/gemini_client.py`.

- Default model: `gemini-3.5-flash-lite`
- Optional model override: `GEMINI_MODEL`
- API key variable: `GEMINI_API_KEY`
- Request timeout: 30 seconds
- Maximum attempts: 3
- Retryable API error codes: 429, 500, 502, 503 and 504
- Retry delay: 2 seconds multiplied by the retry attempt number

The API key must remain in the local `.env` file and must never be committed to the repository.

## 17. Limitations

- Gemini client checks used mocked/offline responses.
- Full live-service semantic validation has not been established.
- The evaluated Member-A checkpoint supports five actions, whereas the backend supports seven.
- TURN_LEFT and TURN_RIGHT outputs were visually similar.
- PICK_OBJECT and DROP_OBJECT outputs were also visually similar.
- Image similarity metrics do not prove correct movement or object interaction.

## 18. Conclusion

The Member 2 module provides natural-language action processing, structured action validation, context-aware instruction handling, ambiguity detection, environment prediction, centralized Gemini API communication and natural-language simulation explanations.

Offline tests and isolated backend integration checks verified the implemented functionality. Supplementary model evaluation covered 900 dataset samples.

Verified results and remaining limitations are documented separately to avoid overstating the project's capabilities.

**Project Role:** Member 2 – Generative AI & LLM Integration

**Repository Branch:** `member2-genai-llm`
