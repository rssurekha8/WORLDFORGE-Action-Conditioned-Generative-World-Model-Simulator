# WorldForge – Member 2: Generative AI & LLM Integration

## 1. Overview

Member 2 is responsible for integrating Generative AI and Large Language Models (LLMs) into the WorldForge project.

The module uses Google's Gemini API to understand natural-language instructions and convert them into structured simulation commands.

It also generates natural-language explanations of simulation results.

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

test_gemini.py
test_action_processor.py
test_explanation_processor.py
```

## 4. Module Responsibilities

### 4.1 Gemini Client

File: `gemini_client.py`

- Loads the Gemini API key from the `.env` file.
- Initializes the Gemini client.
- Provides a reusable function to generate AI responses.

### 4.2 Action Processor

File: `action_processor.py`

- Accepts natural-language instructions.
- Identifies the requested simulation action.
- Extracts action parameters.
- Converts instructions into structured JSON.
- Validates actions and parameters.
- Handles invalid instructions and API errors.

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
- Defines action-processing instructions.
- Provides simulation explanation instructions.

### 4.4 Explanation Processor

File: `explanation_processor.py`

- Accepts simulation action details.
- Accepts the environment result.
- Uses Gemini to generate a natural-language explanation.
- Avoids inventing environmental changes not provided by the simulation.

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

## 7. Running the Modules

Test Gemini API:

```bash
py test_gemini.py
```

Test natural-language action processing:

```bash
py test_action_processor.py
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

## 9. Example Simulation Explanation

Input:

- Action: MOVE_FORWARD
- Distance: 2
- Environment result: Robot moved from (0, 0) to (0, 2).

Generated explanation:

"The robot moved forward by two units. Its position changed from (0, 0) to (0, 2)."

## 10. Testing Results

The following tests have been performed:

1. Gemini API connection test – Successful.
2. Natural-language action processing – Successful.
3. Action identification – Successful.
4. Parameter extraction – Successful.
5. Invalid instruction handling – Successful.
6. Prompt template integration – Successful.
7. Simulation explanation generation – Successful.

These are standalone module tests. Full integration with the WorldForge simulation engine and backend is still pending.

## 11. Future Integration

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

## 12. Conclusion

The Member 2 Generative AI and LLM Integration module provides natural-language action processing, structured JSON command generation, reusable prompt templates, input validation, error handling, and AI-generated simulation explanations for the WorldForge project.
