# WorldForge Backend (Member C)

FastAPI backend that connects the screen, the Gemini AI module and the simulation.

## Flow of POST /action

1. The user sends an instruction in English.
2. Gemini (genai_module) changes it into an action and parameters.
3. state_manager.py (Member 1) changes the robot state.
4. Gemini writes an explanation and predicts environment changes.
5. The backend sends back the action, state, explanation and prediction.

## Setup

1. Go to the backend folder.
2. Make a virtual environment:  python -m venv venv
3. Turn it on (Windows):  venv\Scripts\activate
4. Install packages:  pip install -r requirements.txt
5. Make a file named .env in the backend folder and write one line:
   GEMINI_API_KEY=your_own_key
   Get your key from Google AI Studio. Never upload .env to GitHub.

## Run

    python -m uvicorn main:app --reload

Open http://127.0.0.1:8000/docs to test the APIs.

## APIs

| API | Job |
|---|---|
| GET / | Shows that the backend is running |
| POST /action | Instruction in English. Uses Gemini. Takes seconds |
| POST /step | Direct action. No Gemini. Very fast. Gym style |
| GET /state | Current robot state |
| GET /history | Old actions |
| POST /reset | Start again |
| WebSocket /ws | Real-time channel. Send {"action": "TURN_LEFT"} and get the same answer as /step. This is a WebSocket, not WebRTC |
Example for POST /action:

    {"instruction": "Move forward by 2 steps"}

Example for POST /step:

    {"action": "MOVE_FORWARD", "parameters": {"distance": 2}}

State format: {"x": 0, "y": 0, "direction": "NORTH", "holding": null}
Directions are NORTH, EAST, SOUTH, WEST. North means y goes down.

Actions: MOVE_FORWARD, MOVE_BACKWARD, TURN_LEFT, TURN_RIGHT,
PICK_OBJECT, DROP_OBJECT, STOP.

## Tests (no internet and no Gemini key needed, except test_actions_match.py)

    python test_backend.py
    python test_api.py
    python test_gym_env.py
    python test_actions_match.py
    python benchmark.py

## Gym-style class

gym_env.py has WorldForgeEnv with reset() and step(action, parameters).

## Known limits

- State and history are kept in memory. They are lost when the server restarts.
- Gemini can give a 503 error when it is busy. The robot still moves.
- The prediction is text. Video frames, DiT, WebRTC and DataChannel are not done.
- POST /action is slow because of Gemini. The 15 ms target is only measured for POST /step.
## Run the whole project

1. Install packages: pip install -r requirements.txt (backend folder and the project folder)
   and: pip install torch torchvision pillow numpy
2. Make the pictures (project folder): python src/generate_dataset.py
3. Terminal 1 (backend folder): python -m uvicorn main:app --reload
4. Terminal 2 (project folder): streamlit run app.py
5. Open the screen, type an instruction, and see the state, explanation and picture.

The image model supports MOVE_FORWARD, TURN_LEFT, TURN_RIGHT, PICK_OBJECT and DROP_OBJECT.
MOVE_BACKWARD and STOP change the state but give no new picture.