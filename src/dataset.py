
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader


ROOT = Path(__file__).resolve().parent.parent

FRAMES_DIR = ROOT / "data" / "frames"
CSV_PATH = ROOT / "data" / "actions.csv"

IMAGE_SIZE = 64

ACTION_TO_ID = {
    "MOVE_FORWARD": 0,
    "TURN_LEFT": 1,
    "TURN_RIGHT": 2,
    "PICK_OBJECT": 3,
    "DROP_OBJECT": 4,
}


class WorldForgeDataset(Dataset):

    def __init__(self):

        self.samples = []

        if not CSV_PATH.exists():
            raise FileNotFoundError(
                f"CSV file not found: {CSV_PATH}"
            )

        with open(
            CSV_PATH,
            "r",
            newline="",
            encoding="utf-8"
        ) as file:

            reader = csv.DictReader(file)

            required_columns = {
                "episode_id",
                "current_frame",
                "next_frame",
                "action",
                "amount"
            }

            if not required_columns.issubset(reader.fieldnames or []):
                raise ValueError(
                    "CSV is missing required columns."
                )

            for row in reader:

                if row["action"] not in ACTION_TO_ID:
                    raise ValueError(
                        f"Unknown action: {row['action']}"
                    )

                current_path = FRAMES_DIR / row["current_frame"]
                next_path = FRAMES_DIR / row["next_frame"]

                if not current_path.exists():
                    raise FileNotFoundError(current_path)

                if not next_path.exists():
                    raise FileNotFoundError(next_path)

                self.samples.append(row)

        if not self.samples:
            raise ValueError("No dataset samples found.")

        self.episode_ids = sorted(
            {
                int(row["episode_id"])
                for row in self.samples
            }
        )

        print("Dataset loaded:", len(self.samples), "pairs")
        print("Episodes:", len(self.episode_ids))

    def __len__(self):
        return len(self.samples)

    def load_image(self, filename):

        image_path = FRAMES_DIR / filename

        with Image.open(image_path) as image:

            image = image.convert("RGB")

            image = image.resize(
                (IMAGE_SIZE, IMAGE_SIZE)
            )

            image_array = np.array(
                image,
                dtype=np.float32
            ) / 255.0

        image_tensor = torch.from_numpy(
            image_array
        ).permute(2, 0, 1)

        return image_tensor

    def __getitem__(self, index):

        sample = self.samples[index]

        current_frame = self.load_image(
            sample["current_frame"]
        )

        next_frame = self.load_image(
            sample["next_frame"]
        )

        action = ACTION_TO_ID[
            sample["action"]
        ]

        amount = float(sample["amount"])

        episode_id = int(sample["episode_id"])

        return (
            current_frame,
            torch.tensor(action, dtype=torch.long),
            torch.tensor(amount, dtype=torch.float32),
            next_frame,
            torch.tensor(episode_id, dtype=torch.long)
        )


if __name__ == "__main__":

    dataset = WorldForgeDataset()

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True
    )

    current, action, amount, target, episode = next(
        iter(loader)
    )

    print("\nDataset test successful!")

    print("Current frame shape:", current.shape)
    print("Action shape:", action.shape)
    print("Amount shape:", amount.shape)
    print("Target frame shape:", target.shape)
    print("Episode IDs:", episode.tolist())

    print("Action IDs:", action.tolist())
    print("Movement amounts:", amount.tolist())
