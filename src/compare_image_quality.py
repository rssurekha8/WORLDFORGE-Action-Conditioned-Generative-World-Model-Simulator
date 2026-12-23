
from pathlib import Path

import csv
import numpy as np
from PIL import Image, ImageDraw

try:
    from .predictor import generate_prediction
except ImportError:
    from predictor import generate_prediction


ROOT = Path(__file__).resolve().parent.parent

FRAME_DIR = ROOT / "data" / "frames"
OUTPUT_DIR = ROOT / "outputs" / "quality_comparison"

IMPROVED_MODEL = ROOT / "outputs" / "worldforge_improved.pth"
QUALITY_MODEL = ROOT / "outputs" / "worldforge_quality.pth"


TEST_CASES = [
    {
        "action": "MOVE_FORWARD",
        "amount": 2,
        "input": "episode_000_frame_00.png",
        "target": "episode_000_frame_01.png"
    },
    {
        "action": "TURN_LEFT",
        "amount": 0,
        "input": "episode_000_turn_input.png",
        "target": "episode_000_turn_left.png"
    },
    {
        "action": "TURN_RIGHT",
        "amount": 0,
        "input": "episode_000_turn_input.png",
        "target": "episode_000_turn_right.png"
    },
    {
        "action": "PICK_OBJECT",
        "amount": 0,
        "input": "episode_000_frame_01.png",
        "target": "episode_000_frame_02.png"
    },
    {
        "action": "DROP_OBJECT",
        "amount": 0,
        "input": "episode_000_frame_06.png",
        "target": "episode_000_frame_07.png"
    }
]


def calculate_metrics(prediction, target):

    pred = np.asarray(
        prediction.convert("RGB"),
        dtype=np.float32
    ) / 255.0

    actual = np.asarray(
        target.convert("RGB"),
        dtype=np.float32
    ) / 255.0

    mae = np.mean(np.abs(pred - actual))
    mse = np.mean((pred - actual) ** 2)

    return float(mae), float(mse)


def main():

    if not IMPROVED_MODEL.exists():
        raise FileNotFoundError(IMPROVED_MODEL)

    if not QUALITY_MODEL.exists():
        raise FileNotFoundError(QUALITY_MODEL)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    rows = []

    labels = [
        "Input",
        "Ground Truth",
        "Improved Model",
        "Quality Model"
    ]

    cell_width = 192
    cell_height = 64
    label_height = 28
    row_height = cell_height + label_height

    comparison = Image.new(
        "RGB",
        (
            cell_width * 4,
            row_height * len(TEST_CASES)
        ),
        "white"
    )

    draw = ImageDraw.Draw(comparison)

    for row_index, case in enumerate(TEST_CASES):

        input_path = FRAME_DIR / case["input"]
        target_path = FRAME_DIR / case["target"]

        if not input_path.exists():
            raise FileNotFoundError(input_path)

        if not target_path.exists():
            raise FileNotFoundError(target_path)

        input_image = Image.open(
            input_path
        ).convert("RGB").resize((64, 64))

        target_image = Image.open(
            target_path
        ).convert("RGB").resize((64, 64))

        improved_prediction = generate_prediction(
            input_path,
            case["action"],
            case["amount"],
            IMPROVED_MODEL
        )

        quality_prediction = generate_prediction(
            input_path,
            case["action"],
            case["amount"],
            QUALITY_MODEL
        )

        improved_mae, improved_mse = calculate_metrics(
            improved_prediction,
            target_image
        )

        quality_mae, quality_mse = calculate_metrics(
            quality_prediction,
            target_image
        )

        images = [
            input_image,
            target_image,
            improved_prediction,
            quality_prediction
        ]

        for column, image in enumerate(images):

            x = column * cell_width
            y = row_index * row_height

            image = image.resize(
                (cell_width, cell_height),
                Image.Resampling.NEAREST
            )

            comparison.paste(image, (x, y))

            if row_index == 0:
                draw.text(
                    (x + 5, y + cell_height + 5),
                    labels[column],
                    fill="black"
                )

        rows.append({
            "action": case["action"],
            "improved_mae": improved_mae,
            "improved_mse": improved_mse,
            "quality_mae": quality_mae,
            "quality_mse": quality_mse
        })

        print("\nACTION:", case["action"])
        print(
            f"Improved model | MAE: {improved_mae:.6f} "
            f"| MSE: {improved_mse:.6f}"
        )
        print(
            f"Quality model  | MAE: {quality_mae:.6f} "
            f"| MSE: {quality_mse:.6f}"
        )

    comparison.save(
        OUTPUT_DIR / "image_quality_comparison.png"
    )

    csv_path = OUTPUT_DIR / "image_quality_metrics.csv"

    with open(
        csv_path,
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 50)
    print("IMAGE QUALITY COMPARISON COMPLETED")
    print("=" * 50)

    print(
        "Comparison image:",
        OUTPUT_DIR / "image_quality_comparison.png"
    )

    print("Metrics CSV:", csv_path)


if __name__ == "__main__":
    main()
