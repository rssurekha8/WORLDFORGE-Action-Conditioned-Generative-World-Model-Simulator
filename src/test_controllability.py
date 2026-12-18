
from pathlib import Path

import torch
import numpy as np
from PIL import Image

try:
    from .predictor import predict_next_frame
    from .dataset import FRAMES_DIR, ACTION_TO_ID
except ImportError:
    from predictor import predict_next_frame
    from dataset import FRAMES_DIR, ACTION_TO_ID


ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "outputs" / "controllability"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def compare_frames(image1, image2):
    """Calculate pixel-level differences."""

    img1 = np.asarray(
        Image.open(image1).convert("RGB"),
        dtype=np.float32
    )

    img2 = np.asarray(
        Image.open(image2).convert("RGB"),
        dtype=np.float32
    )

    mae = np.mean(np.abs(img1 - img2))
    mse = np.mean((img1 - img2) ** 2)

    return mae, mse


def run_test():

    # Select the paired-turn starting image
    input_frame = FRAMES_DIR / "episode_000_turn_input.png"

    if not input_frame.exists():
        raise FileNotFoundError(
            f"Paired-turn input not found: {input_frame}"
        )

    print("Input frame:", input_frame.name)

    print("Input frame:", input_frame.name)

    # Generate left prediction
    left_result = predict_next_frame(
    input_frame,
    "TURN_LEFT",
    amount=0.0,
    output_path=OUTPUT_DIR / "turn_left.png"
)

    # Generate right prediction
    right_result = predict_next_frame(
    input_frame,
    "TURN_RIGHT",
    amount=0.0,
    output_path=OUTPUT_DIR / "turn_right.png"
)

    # Compare predictions
    mae, mse = compare_frames(
        left_result["prediction_path"],
        right_result["prediction_path"]
    )

    print("\nCONTROLLABILITY TEST RESULTS")
    print("--------------------------------")

    print("Left prediction:",
          left_result["prediction_path"])

    print("Right prediction:",
          right_result["prediction_path"])

    print("MAE:", round(float(mae), 6))
    print("MSE:", round(float(mse), 6))

    if mae > 0:
        print("\nDifferent predictions detected.")
    else:
        print("\nWARNING: Both predictions are identical.")

    print("\nTest completed.")


if __name__ == "__main__":
    run_test()
