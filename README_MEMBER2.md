# WorldForge – Member 2: Generative AI & LLM Integration

## 1. Overview

Member 2 is responsible for integrating Generative AI and Large Language Models (LLMs) into the WorldForge project.

The module uses Google's Gemini API to understand natural-language instructions and convert them into structured simulation commands.

It also supports context-aware instructions, clarification of incomplete commands, environment change prediction, and natural-language explanations of simulation results.

## 2. Technologies Used

- Python
- Google Gemini API
- Gemini 2.5 Flash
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

**Total: 14 reported module test cases passed.**

The Gemini API connection test was also performed separately.

These are standalone module tests. Full integration with the WorldForge simulation engine and backend is still pending.

## 14. Future Integration

The Member 2 module is intended to connect with the backend and simulation engine.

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