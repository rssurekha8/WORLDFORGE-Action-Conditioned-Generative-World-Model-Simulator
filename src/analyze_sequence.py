
from pathlib import Path
import numpy as np
from PIL import Image
import csv

ROOT = Path(__file__).resolve().parent.parent

SEQUENCE_DIR = ROOT / "outputs" / "generated_sequence"

OUTPUT_CSV = SEQUENCE_DIR / "sequence_drift_metrics.csv"


def analyze_sequence():

    frame_paths = sorted(
        SEQUENCE_DIR.glob("frame_*.png")
    )

    if len(frame_paths) < 2:
        raise ValueError("Not enough generated frames.")

    previous = None
    rows = []

    print("\nWORLD FORGE - SEQUENCE DRIFT ANALYSIS\n")

    for frame_path in frame_paths:

        image = Image.open(frame_path).convert("RGB")

        array = np.asarray(
            image,
            dtype=np.float32
        ) / 255.0

        mean_intensity = float(array.mean())
        std_intensity = float(array.std())

        if previous is None:
            mae = 0.0
        else:
            mae = float(
                np.abs(array - previous).mean()
            )

        rows.append([
            frame_path.name,
            mean_intensity,
            std_intensity,
            mae
        ])

        print(
            f"{frame_path.name} | "
            f"Mean: {mean_intensity:.5f} | "
            f"Std: {std_intensity:.5f} | "
            f"Frame MAE: {mae:.5f}"
        )

        previous = array

    with open(OUTPUT_CSV, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "Frame",
            "Mean Intensity",
            "Std Intensity",
            "Difference From Previous Frame"
        ])

        writer.writerows(rows)

    print("\nAnalysis completed!")
    print("Saved:", OUTPUT_CSV)


if __name__ == "__main__":
    analyze_sequence()
