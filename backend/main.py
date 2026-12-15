
from pathlib import Path
import uuid
from fastapi import FastAPI
from pydantic import BaseModel

from genai_module.action_processor import process_action
from src.predictor import predict_next_frame


app = FastAPI(title="World Forge Backend")


ROOT = Path(__file__).resolve().parent.parent

INITIAL_FRAME = ROOT / "data" / "frames" / "episode_000_frame_00.png"


class ActionRequest(BaseModel):
    instruction: str
    image_path: str | None = None


@app.get("/")
def home():
    return {
        "message": "World Forge backend is running"
    }


@app.post("/action")
def do_action(request: ActionRequest):

    if not request.instruction.strip():
        return {
            "success": False,
            "message": "Please enter an instruction."
        }

    # Step 1: Process natural-language instruction using Gemini
    result = process_action(request.instruction)

    if not result["valid"]:
        return {
            "success": False,
            "message": result["explanation"],
            "action": None,
            "parameters": {},
            "state": None,
            "explanation": result["explanation"]
        }

    action_name = result["action"]
    parameters = result["parameters"]

    # Step 2: Get movement amount
    amount = parameters.get(
        "distance",
        parameters.get("amount", 0.0)
    )

    # Step 3: Generate the next environment image
       # Step 3: Generate the next environment image
    try:

        current_frame = (
            Path(request.image_path)
            if request.image_path
            else INITIAL_FRAME
        )

        # Create a unique filename for every prediction
        prediction_dir = ROOT / "outputs" / "predictions"
        prediction_dir.mkdir(parents=True, exist_ok=True)

        next_frame_path = (
            prediction_dir / f"predicted_{uuid.uuid4().hex}.png"
        )

        prediction = predict_next_frame(
            image_path=str(current_frame),
            action_name=action_name,
            amount=float(amount),
            output_path=str(next_frame_path)
        )

        return {
            "success": True,
            "action": action_name,
            "parameters": parameters,
            "state": None,
            "prediction": prediction,
            "explanation": result["explanation"]
        }

    except (ValueError, FileNotFoundError) as error:

        return {
            "success": False,
            "action": action_name,
            "parameters": parameters,
            "state": None,
            "message": str(error),
            "explanation": result["explanation"]
        }
        st.write("DEBUG - Prediction Response:")
        st.json(prediction)

    except Exception as error:

        return {
            "success": False,
            "message": f"Prediction failed: {str(error)}"
        }