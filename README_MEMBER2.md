# WorldForge – Member 2: Generative AI & LLM Integration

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

The following standalone module tests were executed successfully:

1. Basic action processing – 4 test cases.
2. Ambiguity handling – 4 test cases.
3. Context-aware action processing – 3 test cases.
4. Environment prediction – 2 test cases.
5. Simulation explanation – 1 test case.

**Earlier standalone module testing: 14 reported test cases passed.**

The Gemini API connection test was also performed separately.

The above results describe earlier standalone module tests. The latest offline unit-test suite completed with 22 passing tests. Full end-to-end validation against the live backend and simulation engine remains pending.

## 14. Future Integration

The Member 2 modules have been connected to the pushed backend /action integration flow. Further end-to-end validation with the simulation engine remains necessary.

Expected workflow:

1. User provides a natural-language instruction.
2. LLM processes the instruction.
3. LLM returns a structured simulation command.
4. Backend forwards the command to the simulation engine.
5. Simulation engine updates the environment.
6. Environment results are passed to the explanation processor.
7. Gemini generates a natural-language explanation.

The final command schema and backend interface must be coordinated with the other team members.

## 15. Conclusion

The Member 2 Generative AI and LLM Integration module provides natural-language action processing, structured JSON command generation, context-aware instruction handling, ambiguity detection, environment change prediction, reusable prompt templates, input validation, API error handling, and AI-generated simulation explanations for the WorldForge project.
## 16. Backend Integration Status - 20 December 2026

The following Member 2 interfaces and configuration details were checked during the integration review:

- Confirmed the Gemini model configuration as `gemini-3.5-flash-lite`.
- Verified `process_action(user_instruction, action_history=None)` for natural-language action processing.
- Confirmed that action history is accepted as a Python list for context-aware processing.
- Verified `generate_simulation_explanation(action, parameters, environment_result)` for generating explanations from actual simulation results.
- An earlier review of the Member-C branch identified a placeholder action response; the current pushed integration flow requires end-to-end verification.
- The Member 2 modules are connected to the pushed backend /action flow. Remaining work includes confirming the canonical simulation state and action schema with Member 1, validating action-history flow with the backend, completing end-to-end API tests, and checking predictions against actual simulator outputs.



## 17. Centralized Gemini Client Configuration

Gemini API calls are managed through genai_module/gemini_client.py.

- Default model: gemini-3.5-flash-lite
- Optional model override: GEMINI_MODEL
- API key variable: GEMINI_API_KEY
- Request timeout: 30 seconds
- Maximum attempts: 3
- Retryable API error codes: 429, 500, 502, 503, and 504
- Retry delay: 2 seconds multiplied by the retry attempt number

The API key must remain in the local .env file and must never be committed to the repository.

Latest offline test command:

python -m pytest test_gemini_client.py test_state_aware.py test_prediction_state_aware.py test_explanation_processor.py -v

Latest reported result: 22 tests passed. This does not represent live API or full end-to-end simulator testing.

## 18. Backend Integration Review and Additional Testing - 22 December 2026

The latest Member-C backend integration was reviewed against the Member 2 GenAI modules.

### Integration Verification

- Verified compatibility of `process_action()`, `generate_simulation_explanation()`, and `predict_environment_changes()` function signatures.
- Confirmed compatibility with all seven supported backend action types.
- Verified that sequential requests receive the updated simulation state and previous action history.

### Additional Test Results

- Backend API tests: 24 passed.
- Sequential state and action-history integration test: Passed.
- Explanation service failure test: Identified an unhandled exception resulting in HTTP 500, even though the action was already applied.
- Concurrent request test: Identified that simultaneous requests can receive the same initial state and history.

### Observations

- Explanation-generation failures should be handled without incorrectly reporting an already-executed action as a failed request.
- Concurrent action processing should be reviewed to ensure that decisions use the appropriate latest simulation state and history.

### Testing Scope

These integration tests used mocked AI responses. They do not represent live Gemini API validation or complete end-to-end simulator testing.

The observations were documented for backend review. No backend source-code changes were made as part of this review.
