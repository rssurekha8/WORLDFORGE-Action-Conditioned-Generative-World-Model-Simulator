
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

try:
    from .dataset import FRAMES_DIR
    from .predictor import predict_next_frame
except ImportError:
    from dataset import FRAMES_DIR
    from predictor import predict_next_frame


ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "data" / "actions.csv"
OUTPUT_DIR = ROOT / "outputs" / "controllability"

EPISODE_ID = 0
IMAGE_SIZE = 64
SCALE = 3

ACTIONS = [
    "MOVE_FORWARD",
    "TURN_LEFT",
    "TURN_RIGHT",
    "PICK_OBJECT",
    "DROP_OBJECT",
]


def load_rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB").resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        )


def calculate_metrics(predicted, target):
    pred = np.asarray(predicted, dtype=np.float32)
    actual = np.asarray(target, dtype=np.float32)

    difference = pred - actual

    mae = np.mean(np.abs(difference))
    mse = np.mean(difference ** 2)

    return float(mae), float(mse)


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not CSV_PATH.exists():
        raise FileNotFoundError(CSV_PATH)

    with open(CSV_PATH, "r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    episode_rows = [
        row for row in rows
        if int(row["episode_id"]) == EPISODE_ID
    ]

    results = []

    print("\nWORLD FORGE ACTION EVALUATION")
    print("-----------------------------------")
    print("Episode:", EPISODE_ID)

    for action_name in ACTIONS:

        matching_rows = [
            row for row in episode_rows
            if row["action"] == action_name
        ]

        if not matching_rows:
            print(f"WARNING: {action_name} not found.")
            continue

        # Use the first matching training example.
        sample = matching_rows[0]

        input_path = FRAMES_DIR / sample["current_frame"]
        target_path = FRAMES_DIR / sample["next_frame"]
        amount = float(sample["amount"])

        print(f"\nEvaluating: {action_name}")
        print("Input:", input_path.name)
        print("Expected:", target_path.name)
        print("Amount:", amount)

        if not input_path.exists() or not target_path.exists():
            raise FileNotFoundError(
                f"Missing frame for action {action_name}"
            )

        input_image = load_rgb(input_path)
        target_image = load_rgb(target_path)

        prediction_path = (
            OUTPUT_DIR / f"{action_name.lower()}_prediction.png"
        )

        result = predict_next_frame(
            image_path=input_path,
            action_name=action_name,
            amount=amount,
            output_path=prediction_path
        )

        predicted_image = load_rgb(
            Path(result["prediction_path"])
        )

        mae, mse = calculate_metrics(
            predicted_image,
            target_image
        )

        results.append({
            "action": action_name,
            "input_frame": input_path.name,
            "target_frame": target_path.name,
            "amount": amount,
            "mae": mae,
            "mse": mse,
            "input_image": input_image,
            "target_image": target_image,
            "predicted_image": predicted_image,
        })

        print(f"MAE: {mae:.4f}")
        print(f"MSE: {mse:.4f}")
        print("Prediction saved:", prediction_path)

    if not results:
        raise RuntimeError("No actions were evaluated.")

    # Create visual comparison sheet.
    panel_width = IMAGE_SIZE * SCALE
    panel_height = IMAGE_SIZE * SCALE

    margin = 15
    label_height = 35
    row_height = panel_height + label_height + margin

    sheet_width = margin * 4 + panel_width * 3
    sheet_height = margin + len(results) * row_height

    sheet = Image.new(
        "RGB",
        (sheet_width, sheet_height),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    headers = [
        "INPUT FRAME",
        "GROUND TRUTH",
        "MODEL PREDICTION"
    ]

    for col, header in enumerate(headers):
        x = margin + col * (panel_width + margin)
        draw.text((x, 5), header, fill="black")

    for index, result in enumerate(results):

        y = margin + index * row_height + label_height

        draw.text(
            (margin, y - 20),
            result["action"],
            fill="blue"
        )

        images = [
            result["input_image"],
            result["target_image"],
            result["predicted_image"],
        ]

        for col, image in enumerate(images):

            x = margin + col * (panel_width + margin)

            image = image.resize(
                (panel_width, panel_height),
                Image.Resampling.NEAREST
            )

            sheet.paste(image, (x, y))

    comparison_path = OUTPUT_DIR / "five_action_evaluation.png"
    sheet.save(comparison_path)

    # Save metrics.
    csv_output = OUTPUT_DIR / "five_action_evaluation_metrics.csv"

    with open(csv_output, "w", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        writer.writerow([
            "action",
            "input_frame",
            "target_frame",
            "amount",
            "MAE",
            "MSE"
        ])

        for result in results:
            writer.writerow([
                result["action"],
                result["input_frame"],
                result["target_frame"],
                result["amount"],
                result["mae"],
                result["mse"],
            ])

    print("\nEVALUATION RESULTS")
    print("-----------------------------------")

    for result in results:
        print(
            f"{result['action']:15} "
            f"| MAE: {result['mae']:.6f} "
            f"| MSE: {result['mse']:.6f}"
        )

    print("\nEvaluation completed!")
    print("Comparison image:", comparison_path)
    print("Metrics CSV:", csv_output)


if __name__ == "__main__":
    main()
