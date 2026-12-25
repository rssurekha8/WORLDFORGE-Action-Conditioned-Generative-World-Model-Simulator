import threading
import time
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field
from genai_module.action_processor import process_action
from genai_module.explanation_processor import generate_simulation_explanation
from genai_module.prediction_processor import predict_environment_changes
from state_manager import apply_action   # Member 1's simulation

app = FastAPI()

START_STATE = {"x": 0, "y": 0, "direction": "NORTH", "holding": None}
state = START_STATE.copy()
history = []
state_lock = threading.Lock()    # only one request changes the state at a time
action_lock = threading.Lock()   # POST /action requests wait for each other
state_version = 0                # goes up every time the state changes

ALLOWED_ACTIONS = ["MOVE_FORWARD", "MOVE_BACKWARD", "TURN_LEFT", "TURN_RIGHT",
                   "PICK_OBJECT", "DROP_OBJECT", "STOP"]


class ActionRequest(BaseModel):
    instruction: str
    image_path: str | None = None   # sent by the screen (frontend)


class StepRequest(BaseModel):
    action: str
    parameters: dict = Field(default_factory=dict)   # safe default


@app.get("/")
def home():
    return {"message": "WorldForge backend is running"}


@app.post("/action")
def do_action(request: ActionRequest):
    # One /action request at a time, so each AI call uses the latest
    # state and action history.
    with action_lock:
        return run_action(request)


def run_action(request: ActionRequest):
    global state, state_version
    started = time.perf_counter()

    if not request.instruction.strip():
        return {"success": False, "message": "Please enter an instruction."}

    # 1. AI understands the instruction
    with state_lock:
        current = state.copy()
        recent = list(history[-5:])
        version_before_ai = state_version
    result = process_action(request.instruction, recent, current_state=current)
    if not result["valid"]:
        return {"success": False, "message": result["explanation"]}

    # 2. Member 1's simulation changes the state
    with state_lock:
        # /step or /reset may have changed the state while the AI was thinking.
        # Then the AI answer is old, so we do not use it.
        if state_version != version_before_ai:
            return {"success": False,
                    "message": "The state changed while the AI was working. "
                               "Please send the instruction again."}
        before = state.copy()
        try:
            state = apply_action(state, result["action"], result["parameters"])
        except ValueError as error:
            return {"success": False, "message": str(error)}
        state_version += 1
        history.append({"instruction": request.instruction,
                        "action": result["action"],
                        "parameters": result["parameters"]})
        after = state.copy()

    # 3. AI explains what happened
    # If this fails, the action is NOT undone.
    try:
        explanation = generate_simulation_explanation(
            result["action"], result["parameters"],
            f"State before: {before}. State after: {after}")
    except Exception as error:
        explanation = f"Explanation failed: {error}"

    # 4. AI predicts environment changes.
    # If this fails, the action is NOT undone.
    try:
        prediction_text = predict_environment_changes(
            result["action"], result["parameters"], current_state=before)
    except Exception as error:
        prediction_text = f"Prediction failed: {error}"

    return {"success": True, "action": result["action"],
            "parameters": result["parameters"], "state": after,
            "explanation": explanation,
            "prediction": {"text": prediction_text},
            "latency_ms": round((time.perf_counter() - started) * 1000, 2)}


@app.post("/step")
def step(request: StepRequest):
    """Fast API for programs (Gym style). No Gemini, so it is very fast."""
    global state, state_version
    started = time.perf_counter()

    action = request.action.strip().upper()
    if action not in ALLOWED_ACTIONS:
        return {"success": False,
                "message": f"Unknown action. Allowed actions: {ALLOWED_ACTIONS}"}

    distance = request.parameters.get("distance")
    if distance is not None and (isinstance(distance, bool)
                                 or not isinstance(distance, (int, float))):
        return {"success": False, "message": "distance must be a number."}

    with state_lock:
        try:
            state = apply_action(state, action, request.parameters)
        except ValueError as error:
            return {"success": False, "message": str(error)}
        state_version += 1
        history.append({"instruction": "(step API)", "action": action,
                        "parameters": request.parameters})
        observation = state.copy()

    return {"success": True,
            "observation": observation,
            "reward": 0.0,
            "done": False,
            "info": {"action": action},
            "latency_ms": round((time.perf_counter() - started) * 1000, 3)}


@app.get("/state")
def get_state():
    with state_lock:
        return state.copy()


@app.get("/history")
def get_history():
    with state_lock:
        return list(history)


@app.post("/reset")
def reset():
    global state, state_version
    with state_lock:
        state = START_STATE.copy()
        state_version += 1
        history.clear()
        observation = state.copy()
    return {"success": True, "observation": observation, "state": observation}


@app.websocket("/ws")
async def websocket_step(websocket: WebSocket):
    """Real-time channel. The screen keeps ONE connection open and sends
    actions like {"action": "TURN_LEFT"}. Each answer is the same as /step."""
    await websocket.accept()
    try:
        while True:
            message = await websocket.receive_json()
            try:
                request = StepRequest(**message)
            except Exception:
                await websocket.send_json(
                    {"success": False,
                     "message": 'Send JSON like {"action": "TURN_LEFT"}'})
                continue
            await websocket.send_json(step(request))
    except WebSocketDisconnect:
        pass