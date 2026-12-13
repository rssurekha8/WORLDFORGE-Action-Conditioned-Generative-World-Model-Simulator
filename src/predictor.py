
from pathlib import Path

import torch
from PIL import Image

try:
    from .model import ActionConditionedModel
    from .dataset import ACTION_TO_ID
except ImportError:
    from model import ActionConditionedModel
    from dataset import ACTION_TO_ID


ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "outputs" / "worldforge_improved.pth"
PREDICTION_DIR = ROOT / "outputs" / "predictions"

IMAGE_SIZE = 64
DEVICE = torch.device("cpu")

_model = None


def load_model():
    """Load the trained WorldForge model once and reuse it."""
    global _model

    if _model is not None:
        return _model

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}. "
            "Run python src/train.py first."
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model = ActionConditionedModel(num_actions=len(ACTION_TO_ID))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    _model = model
    return _model


def predict_next_frame(
    image_path,
    action_name,
    amount=0.0,
    output_path=None
):
    """
    Predict the next warehouse frame.

    Args:
        image_path: Path to the current warehouse image.
        action_name: MOVE_FORWARD, TURN_LEFT, TURN_RIGHT,
                     PICK_OBJECT, or DROP_OBJECT.
        amount: Movement amount. Use 0 for non-movement actions.
        output_path: Optional path for saving the predicted image.

    Returns:
        Dictionary containing success, action, amount,
        prediction path and image size.
    """

    action_name = action_name.upper().strip()

    if action_name not in ACTION_TO_ID:
        raise ValueError(
            f"Unsupported action: {action_name}. "
            f"Supported actions: {list(ACTION_TO_ID.keys())}"
        )

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(f"Input image not found: {image_path}")

    amount = float(amount)

    if amount < 0:
        raise ValueError("Movement amount cannot be negative.")

    # Load and preprocess current frame
    image = Image.open(image_path).convert("RGB")
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE))

    image_tensor = torch.tensor(
        list(image.getdata()),
        dtype=torch.float32
    )

    image_tensor = image_tensor.reshape(
        IMAGE_SIZE, IMAGE_SIZE, 3
    ).permute(2, 0, 1) / 255.0

    image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

    # Prepare action and amount
    action_tensor = torch.tensor(
        [ACTION_TO_ID[action_name]],
        dtype=torch.long,
        device=DEVICE
    )

    amount_tensor = torch.tensor(
        [amount],
        dtype=torch.float32,
        device=DEVICE
    )

    # Predict next frame
    model = load_model()

    with torch.no_grad():
        prediction = model(
            image_tensor,
            action_tensor,
            amount_tensor
        )

    prediction = prediction.squeeze(0).cpu().clamp(0, 1)

    # Convert prediction tensor into an image
    prediction_image = (
        prediction.permute(1, 2, 0).numpy() * 255
    ).round().astype("uint8")

    result_image = Image.fromarray(prediction_image)

    # Save predicted frame
    if output_path is None:
        PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
        output_path = PREDICTION_DIR / "predicted_next_frame.png"
    else:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

    result_image.save(output_path)

    return {
        "success": True,
        "action": action_name,
        "amount": amount,
        "prediction_path": str(output_path),
        "image_width": IMAGE_SIZE,
        "image_height": IMAGE_SIZE
    }


if __name__ == "__main__":
    print("WorldForge prediction module")
    print("Supported actions:", list(ACTION_TO_ID.keys()))
    print("Model file:", MODEL_PATH)
    print("Model exists:", MODEL_PATH.exists())

    if MODEL_PATH.exists():
        print("Loading trained model...")
        load_model()
        print("Model loaded successfully!")
        print("Prediction module is ready.")
    else:
        print("Train the model first using: python src/train.py")
