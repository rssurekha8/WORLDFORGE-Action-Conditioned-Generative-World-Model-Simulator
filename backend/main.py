
from pathlib import Path
import uuid
import threading

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from aiortc import RTCPeerConnection, RTCSessionDescription
from src.webrtc_stream import WorldVideoTrack

from genai_module.action_processor import process_action
from src.predictor import predict_next_frame
from src.dataset import ACTION_TO_ID

import sys
import threading
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from genai_module.action_processor import process_action
from genai_module.explanation_processor import generate_simulation_explanation
from genai_module.prediction_processor import predict_environment_changes
if __package__:
    from .state_manager import apply_action
else:
    from state_manager import apply_action  # Member 1's simulation

# ---- Surekha's image model and WebRTC (optional) ----
# The backend also works when these packages or model files are missing.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    from src.predictor import predict_next_frame
    from src.dataset import ACTION_TO_ID
except Exception:
    predict_next_frame = None
    ACTION_TO_ID = {}

try:
    from aiortc import RTCPeerConnection, RTCSessionDescription
    from src.webrtc_stream import WorldVideoTrack
    WEBRTC_READY = True
except Exception:
    WEBRTC_READY = False

app = FastAPI(title="World Forge Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

ROOT = Path(__file__).resolve().parent.parent

INITIAL_FRAME = (
    ROOT / "data" / "frames" / "episode_000_frame_00.png"
)

PREDICTION_DIR = ROOT / "outputs" / "predictions"
PREDICTION_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = ROOT / "outputs" / "worldforge_residual.pth"

# Store the latest frame for each browser session.
sessions = {}
sessions_lock = threading.Lock()
# Active WebRTC connections
pcs = set()
START_STATE = {"x": 0, "y": 0, "direction": "NORTH", "holding": None}
state = START_STATE.copy()
history = []
state_lock = threading.Lock()    # only one request changes the state at a time
action_lock = threading.Lock()   # POST /action requests wait for each other
state_version = 0                # goes up every time the state changes

ALLOWED_ACTIONS = ["MOVE_FORWARD", "MOVE_BACKWARD", "TURN_LEFT", "TURN_RIGHT",
                   "PICK_OBJECT", "DROP_OBJECT", "STOP"]

# ---- Image frames, one per browser session ----
INITIAL_FRAME = ROOT / "data" / "frames" / "episode_000_frame_00.png"
PREDICTION_DIR = ROOT / "outputs" / "predictions"
RESIDUAL_MODEL = ROOT / "outputs" / "worldforge_residual.pth"
IMPROVED_MODEL = ROOT / "outputs" / "worldforge_improved.pth"
if RESIDUAL_MODEL.exists():
    MODEL_PATH = RESIDUAL_MODEL
elif IMPROVED_MODEL.exists():
    MODEL_PATH = IMPROVED_MODEL
else:
    MODEL_PATH = None
sessions = {}
sessions_lock = threading.Lock()
pcs = set()   # active WebRTC connections


class ActionRequest(BaseModel):
    instruction: str
    session_id: str | None = None
    image_path: str | None = None
    image_path: str | None = None   # sent by the screen (frontend)
    session_id: str | None = None


class StepRequest(BaseModel):
    action: str
    parameters: dict = Field(default_factory=dict)   # safe default


class ResetRequest(BaseModel):
    session_id: str | None = None


class ControlRequest(BaseModel):
    session_id: str | None = None
    action: str
    amount: float = 1.0

class ResetRequest(BaseModel):
    session_id: str | None = None

class OfferRequest(BaseModel):
    sdp: str
    type: str


@app.post("/offer")
async def create_offer(request: OfferRequest):

    pc = RTCPeerConnection()
    pcs.add(pc)

    @pc.on("connectionstatechange")
    async def on_connectionstatechange():
        if pc.connectionState in ["failed", "closed"]:
            await pc.close()
            pcs.discard(pc)

    try:
        offer = RTCSessionDescription(
            sdp=request.sdp,
            type=request.type
        )

        await pc.setRemoteDescription(offer)

        pc.addTrack(WorldVideoTrack())

        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)

        return {
            "sdp": pc.localDescription.sdp,
            "type": pc.localDescription.type
        }

    except Exception:
        await pc.close()
        pcs.discard(pc)
        raise

def get_current_frame(session_id):
    with sessions_lock:
        if session_id not in sessions:
            sessions[session_id] = INITIAL_FRAME
        return sessions[session_id]


def predict_image(session_id, action, parameters, image_path=None):
    """Next image from Surekha's model. Gives a dictionary.
    If anything is missing, it gives {"image_error": "..."} and never crashes."""
    if predict_next_frame is None:
        return {"image_error": "Image model is not installed."}
    if action not in ACTION_TO_ID:
        return {"image_error": f"The image model does not support {action}."}
    try:
        amount = parameters.get("distance", parameters.get("amount", 0.0))
        current = Path(image_path) if image_path else get_current_frame(session_id)
        if not Path(current).is_file():
            return {"image_error": f"Input image not found: {current}"}
        PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
        output = PREDICTION_DIR / f"predicted_{uuid.uuid4().hex}.png"
        result = predict_next_frame(
            image_path=str(current), action_name=action, amount=float(amount),
            output_path=str(output), model_path=MODEL_PATH)
        with sessions_lock:
            sessions[session_id] = output
        if not isinstance(result, dict):
            result = {"prediction_path": str(output)}
        return result
    except Exception as error:
        return {"image_error": f"Image prediction failed: {error}"}


@app.get("/")
def home():
    return {
        "message": "World Forge backend is running",
        "model": "Residual V2",
        "actions": list(ACTION_TO_ID.keys())
    }


def create_session():
    session_id = uuid.uuid4().hex

    with sessions_lock:
        sessions[session_id] = INITIAL_FRAME

    return session_id


def get_current_frame(session_id):
    with sessions_lock:
        if session_id not in sessions:
            sessions[session_id] = INITIAL_FRAME

        return sessions[session_id]


def generate_action(session_id, action, amount):

    action = action.upper().strip()

    if action not in ACTION_TO_ID:
        raise ValueError(f"Unsupported action: {action}")

    if amount < 0:
        raise ValueError("Movement amount cannot be negative.")

    current_frame = get_current_frame(session_id)

    next_frame = (
        PREDICTION_DIR /
        f"predicted_{uuid.uuid4().hex}.png"
    )

    prediction = predict_next_frame(
        image_path=str(current_frame),
        action_name=action,
        amount=float(amount),
        output_path=str(next_frame),
        model_path=MODEL_PATH
    )

    with sessions_lock:
        sessions[session_id] = next_frame

    return {
        "success": True,
        "session_id": session_id,
        "action": action,
        "amount": amount,
        "prediction": prediction,
        "image_url": f"/frame/{session_id}"
    }


@app.post("/reset")
def reset_world(request: ResetRequest):

    session_id = request.session_id or uuid.uuid4().hex

    with sessions_lock:
        sessions[session_id] = INITIAL_FRAME

    return {
        "success": True,
        "session_id": session_id,
        "message": "World reset successfully.",
        "image_url": f"/frame/{session_id}"
    }


@app.post("/control")
def control_world(request: ControlRequest):

    try:
        session_id = request.session_id or uuid.uuid4().hex

        if request.session_id is None:
            create_session_with_id(session_id)

        return generate_action(
            session_id,
            request.action,
            request.amount
        )

    except (ValueError, FileNotFoundError) as error:
        return {
            "success": False,
            "message": str(error)
        }

    except Exception as error:
        return {
            "success": False,
            "message": f"Prediction failed: {str(error)}"
        }


def create_session_with_id(session_id):

    with sessions_lock:
        if session_id not in sessions:
            sessions[session_id] = INITIAL_FRAME


@app.get("/frame/{session_id}")
def get_frame(session_id: str):

    frame_path = get_current_frame(session_id)

    return FileResponse(
        path=str(frame_path),
        media_type="image/png"
    )
    return {"message": "WorldForge backend is running",
            "image_model": predict_next_frame is not None,
            "webrtc": WEBRTC_READY}


@app.post("/action")
def do_action(request: ActionRequest):

    if not request.instruction.strip():
        return {
            "success": False,
            "message": "Please enter an instruction."
        }

    try:
        result = process_action(request.instruction)

        if not result["valid"]:
            return {
                "success": False,
                "message": result["explanation"],
                "action": None
            }

        action_name = result["action"]

        amount = result["parameters"].get(
            "distance",
            result["parameters"].get("amount", 0.0)
        )

        session_id = request.session_id or uuid.uuid4().hex

        if request.image_path:
            current_frame = Path(request.image_path)

            if not current_frame.is_file():
                raise FileNotFoundError(
                    f"Input image not found: {current_frame}"
                )

            create_session_with_id(session_id)

            with sessions_lock:
                sessions[session_id] = current_frame

        else:
            create_session_with_id(session_id)

        response = generate_action(
            session_id,
            action_name,
            float(amount)
        )

        response["parameters"] = result["parameters"]
        response["explanation"] = result["explanation"]

        return response

    except Exception as error:
        return {
            "success": False,
            "message": f"Action failed: {str(error)}"
        }
    # One /action request at a time, so each AI call uses the latest
    # state and action history.
    with action_lock:
        return run_action(request)


def run_action(request: ActionRequest):
    global state, state_version
    started = time.perf_counter()
    session_id = request.session_id or uuid.uuid4().hex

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

    # 4. AI predicts environment changes (text).
    # If this fails, the action is NOT undone.
    try:
        prediction_text = predict_environment_changes(
            result["action"], result["parameters"], current_state=before)
    except Exception as error:
        prediction_text = f"Prediction failed: {error}"

    # 5. Image model predicts the next picture (Surekha's model).
    # If this fails, the action is NOT undone.
    prediction = predict_image(session_id, result["action"],
                               result["parameters"], request.image_path)
    prediction["text"] = prediction_text

    return {"success": True, "action": result["action"],
            "parameters": result["parameters"], "state": after,
            "explanation": explanation,
            "prediction": prediction,
            "session_id": session_id,
            "image_url": f"/frame/{session_id}",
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
def reset(request: ResetRequest | None = None):
    global state, state_version
    session_id = (request.session_id if request else None) or uuid.uuid4().hex
    with state_lock:
        state = START_STATE.copy()
        state_version += 1
        history.clear()
        observation = state.copy()
    with sessions_lock:
        sessions[session_id] = INITIAL_FRAME
    return {"success": True, "observation": observation, "state": observation,
            "session_id": session_id, "image_url": f"/frame/{session_id}"}


# ---- Image and video routes (from Surekha's backend) ----
@app.post("/control")
def control_world(request: ControlRequest):
    """Image only: next picture from the image model. It does not use Gemini."""
    session_id = request.session_id or uuid.uuid4().hex
    action = request.action.upper().strip()
    if request.amount < 0:
        return {"success": False, "message": "Movement amount cannot be negative."}
    prediction = predict_image(session_id, action, {"amount": request.amount})
    if "image_error" in prediction:
        return {"success": False, "message": prediction["image_error"]}
    return {"success": True, "session_id": session_id, "action": action,
            "amount": request.amount, "prediction": prediction,
            "image_url": f"/frame/{session_id}"}


@app.get("/frame/{session_id}")
def get_frame(session_id: str):
    frame_path = get_current_frame(session_id)
    if not Path(frame_path).is_file():
        return {"success": False, "message": f"Frame not found: {frame_path}"}
    return FileResponse(path=str(frame_path), media_type="image/png")


@app.post("/offer")
async def create_offer(request: OfferRequest):
    """WebRTC video stream (Surekha's work)."""
    if not WEBRTC_READY:
        return {"success": False,
                "message": "WebRTC is not installed. Run: pip install aiortc av"}
    pc = RTCPeerConnection()
    pcs.add(pc)

    @pc.on("connectionstatechange")
    async def on_connectionstatechange():
        if pc.connectionState in ["failed", "closed"]:
            await pc.close()
            pcs.discard(pc)

    try:
        offer = RTCSessionDescription(sdp=request.sdp, type=request.type)
        await pc.setRemoteDescription(offer)
        pc.addTrack(WorldVideoTrack())
        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)
        return {"sdp": pc.localDescription.sdp,
                "type": pc.localDescription.type}
    except Exception:
        await pc.close()
        pcs.discard(pc)
        raise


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
