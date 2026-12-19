import time
from fastapi import FastAPI
from pydantic import BaseModel
from genai_module.action_processor import process_action
from genai_module.explanation_processor import generate_simulation_explanation
from genai_module.prediction_processor import predict_environment_changes
from state_manager import apply_action   # Member 1's simulation

app = FastAPI()

START_STATE = {"x": 0, "y": 0, "direction": "NORTH", "holding": None}
state = START_STATE.copy()
history = []


class ActionRequest(BaseModel):
    instruction: str
    image_path: str | None = None   # sent by the screen (frontend)


class StepRequest(BaseModel):
    action: str
    parameters: dict = {}


@app.get("/")
def home():
    return {"message": "WorldForge backend is running"}


@app.post("/action")
def do_action(request: ActionRequest):
    global state
    started = time.perf_counter()

    if not request.instruction.strip():
        return {"success": False, "message": "Please enter an instruction."}

    # 1. AI understands the instruction
    result = process_action(request.instruction, history[-5:], current_state=state)
    if not result["valid"]:
        return {"success": False, "message": result["explanation"]}

    # 2. Member 1's simulation changes the state
    before = state.copy()
    try:
        state = apply_action(state, result["action"], result["parameters"])
    except ValueError as error:
        return {"success": False, "message": str(error)}

    history.append({"instruction": request.instruction,
                    "action": result["action"],
                    "parameters": result["parameters"]})

    # 3. AI explains what happened
    explanation = generate_simulation_explanation(
        result["action"], result["parameters"],
        f"State before: {before}. State after: {state}")

    # 4. AI predicts environment changes.
    # If this fails, the action is NOT undone.
    try:
        prediction_text = predict_environment_changes(
            result["action"], result["parameters"], current_state=before)
    except Exception as error:
        prediction_text = f"Prediction failed: {error}"

    return {"success": True, "action": result["action"],
            "parameters": result["parameters"], "state": state,
            "explanation": explanation,
            "prediction": {"text": prediction_text},
            "latency_ms": round((time.perf_counter() - started) * 1000, 2)}


@app.post("/step")
def step(request: StepRequest):
    """Fast API for programs (Gym style). No Gemini, so it is very fast."""
    global state
    started = time.perf_counter()
    try:
        state = apply_action(state, request.action, request.parameters)
    except ValueError as error:
        return {"success": False, "message": str(error)}

    history.append({"instruction": "(step API)",
                    "action": request.action.upper(),
                    "parameters": request.parameters})
    return {"success": True,
            "observation": state,
            "reward": 0.0,
            "done": False,
            "info": {"action": request.action.upper()},
            "latency_ms": round((time.perf_counter() - started) * 1000, 3)}


@app.get("/state")
def get_state():
    return state


@app.get("/history")
def get_history():
    return history


@app.post("/reset")
def reset():
    global state
    state = START_STATE.copy()
    history.clear()
    return {"success": True, "observation": state, "state": state}