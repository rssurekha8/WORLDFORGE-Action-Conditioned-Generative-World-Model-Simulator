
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


class ActionRequest(BaseModel):
    instruction: str
    session_id: str | None = None
    image_path: str | None = None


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
