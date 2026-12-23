
import csv
from pathlib import Path

import torch
from tqdm import tqdm

from vae_encoder import WorldForgeVAE


ROOT = Path(__file__).resolve().parent.parent

FRAMES_DIR = ROOT / "data" / "frames"
CSV_PATH = ROOT / "data" / "actions.csv"
OUTPUT_DIR = ROOT / "outputs" / "latents"

ACTION_TO_ID = {
    "MOVE_FORWARD": 0,
    "TURN_LEFT": 1,
    "TURN_RIGHT": 2,
    "PICK_OBJECT": 3,
    "DROP_OBJECT": 4,
}


def prepare_latent_dataset():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("World Forge Latent Dataset Preparation")
    print("=" * 45)

    vae = WorldForgeVAE()

    current_latents = []
    next_latents = []
    actions = []
    amounts = []
    episode_ids = []

    with open(CSV_PATH, "r", newline="") as file:
        rows = list(csv.DictReader(file))

    print(f"Dataset pairs: {len(rows)}")

    for row in tqdm(rows, desc="Encoding frames"):
        current_path = FRAMES_DIR / row["current_frame"]
        next_path = FRAMES_DIR / row["next_frame"]

        if not current_path.exists() or not next_path.exists():
            raise FileNotFoundError(
                f"Missing frame: {current_path} or {next_path}"
            )

        action = row["action"]

        if action not in ACTION_TO_ID:
            raise ValueError(f"Unknown action: {action}")

        current_latent = vae.encode_image(current_path)
        next_latent = vae.encode_image(next_path)

        current_latents.append(current_latent.squeeze(0))
        next_latents.append(next_latent.squeeze(0))

        actions.append(ACTION_TO_ID[action])
        amounts.append(float(row["amount"]))
        episode_ids.append(int(row["episode_id"]))

    dataset = {
        "current_latents": torch.stack(current_latents),
        "next_latents": torch.stack(next_latents),
        "actions": torch.tensor(actions, dtype=torch.long),
        "amounts": torch.tensor(amounts, dtype=torch.float32),
        "episode_ids": torch.tensor(episode_ids, dtype=torch.long),
        "action_to_id": ACTION_TO_ID,
    }

    output_path = OUTPUT_DIR / "worldforge_latents.pt"

    torch.save(dataset, output_path)

    print("\nLATENT DATASET CREATED")
    print("=" * 45)
    print("Pairs:", len(actions))
    print("Current latent shape:", dataset["current_latents"].shape)
    print("Next latent shape:", dataset["next_latents"].shape)
    print("Actions shape:", dataset["actions"].shape)
    print("Amounts shape:", dataset["amounts"].shape)
    print("Episode IDs shape:", dataset["episode_ids"].shape)
    print("Saved to:", output_path)


if __name__ == "__main__":
    prepare_latent_dataset()
