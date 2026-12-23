
from pathlib import Path

import torch
from PIL import Image

try:
    from .model import (
        ActionConditionedModel,
        ResidualActionConditionedModel
    )
    from .dataset import ACTION_TO_ID
except ImportError:
    from model import (
        ActionConditionedModel,
        ResidualActionConditionedModel
    )
    from dataset import ACTION_TO_ID


ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "outputs"

MODEL_PATH = OUTPUT_DIR / "worldforge_improved.pth"
QUALITY_MODEL_PATH = OUTPUT_DIR / "worldforge_quality.pth"
RESIDUAL_MODEL_PATH = OUTPUT_DIR / "worldforge_residual.pth"

PREDICTION_DIR = OUTPUT_DIR / "predictions"

IMAGE_SIZE = 64
DEVICE = torch.device("cpu")

_models = {}


def load_model(model_path=None):

    if model_path is None:
        model_path = RESIDUAL_MODEL_PATH

    model_path = Path(model_path).resolve()

    if model_path in _models:
        return _models[model_path]

    if not model_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {model_path}"
        )

    checkpoint = torch.load(
        model_path,
        map_location=DEVICE,
        weights_only=True
    )

    saved_actions = checkpoint.get("action_to_id")

    if saved_actions is not None and saved_actions != ACTION_TO_ID:
        raise ValueError(
            "Checkpoint action mapping does not match dataset.py"
        )

    # Select architecture based on checkpoint
    if model_path.name == "worldforge_residual.pth":
        model = ResidualActionConditionedModel(
            num_actions=len(ACTION_TO_ID)
        )
    else:
        model = ActionConditionedModel(
            num_actions=len(ACTION_TO_ID)
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    _models[model_path] = model

    print("Loaded model:", model_path.name)

    return model


def preprocess_image(image_path):

    image = Image.open(image_path).convert("RGB")

    image = image.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.BILINEAR
    )

    image_tensor = torch.tensor(
        list(image.getdata()),
        dtype=torch.float32
    )

    image_tensor = image_tensor.reshape(
        IMAGE_SIZE,
        IMAGE_SIZE,
        3
    ).permute(2, 0, 1) / 255.0

    return image_tensor.unsqueeze(0).to(DEVICE)


def generate_prediction(
    image_path,
    action_name,
    amount=0.0,
    model_path=None
):

    action_name = action_name.upper().strip()

    if action_name not in ACTION_TO_ID:
        raise ValueError(
            f"Unsupported action: {action_name}"
        )

    image_tensor = preprocess_image(image_path)

    action_tensor = torch.tensor(
        [ACTION_TO_ID[action_name]],
        dtype=torch.long,
        device=DEVICE
    )

    amount_tensor = torch.tensor(
        [float(amount)],
        dtype=torch.float32,
        device=DEVICE
    )

    model = load_model(model_path)

    with torch.no_grad():
        prediction = model(
            image_tensor,
            action_tensor,
            amount_tensor
        )

    prediction = prediction.squeeze(0).cpu().clamp(0, 1)

    prediction_image = (
        prediction.permute(1, 2, 0).numpy() * 255
    ).round().astype("uint8")

    return Image.fromarray(prediction_image)


def predict_next_frame(
    image_path,
    action_name,
    amount=0.0,
    output_path=None,
    model_path=None
):

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Input image not found: {image_path}"
        )

    amount = float(amount)

    if amount < 0:
        raise ValueError(
            "Movement amount cannot be negative."
        )

    result_image = generate_prediction(
        image_path,
        action_name,
        amount,
        model_path
    )

    if output_path is None:
        PREDICTION_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        output_path = (
            PREDICTION_DIR / "predicted_next_frame.png"
        )

    else:
        output_path = Path(output_path)
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

    result_image.save(output_path)

    return {
        "success": True,
        "action": action_name.upper().strip(),
        "amount": amount,
        "prediction_path": str(output_path),
        "image_width": IMAGE_SIZE,
        "image_height": IMAGE_SIZE
    }


if __name__ == "__main__":

    print("World Forge Residual V2 Predictor")

    print(
        "Checkpoint exists:",
        RESIDUAL_MODEL_PATH.exists()
    )

    model = load_model()

    print("Residual V2 model ready!")
