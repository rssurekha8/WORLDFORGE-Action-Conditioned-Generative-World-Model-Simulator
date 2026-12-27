import csv
import random
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageChops

from action_conditioned_dit import ActionConditionedDiT
from latent_sequence_dataset import LatentSequenceDataset
from vae_encoder import WorldForgeVAE
from generate_dataset import (
    ACTIONS,
    NUM_EPISODES,
    create_starting_position,
    execute_action,
    draw_warehouse,
)

ROOT = Path(__file__).resolve().parent.parent
FRAMES = ROOT / "data" / "frames"


def main():
    checkpoint = torch.load(
        ROOT / "outputs/worldforge_latent_transformer.pth",
        map_location="cpu",
        weights_only=True,
    )

    model = ActionConditionedDiT(
        **checkpoint["model_config"]
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    dataset = LatentSequenceDataset(sequence_length=3)

    with open(
        ROOT / "data/actions.csv",
        newline="",
        encoding="utf-8-sig",
    ) as f:
        rows = list(csv.DictReader(f))

    val_episodes = {
        int(e) for e in checkpoint["validation_episodes"]
    }

    mapping = checkpoint["action_to_id"]
    left = mapping["TURN_LEFT"]
    right = mapping["TURN_RIGHT"]

    # Find histories ending at frame 02.
    histories = {}
    for i, chain in enumerate(dataset.samples):
        row = rows[chain[-1]]
        episode = int(row["episode_id"])

        if (
            episode in val_episodes
            and row["current_frame"].endswith("_frame_02.png")
        ):
            histories[episode] = i

    print("Validation episodes:", len(val_episodes))
    print("Candidate histories:", len(histories))

    if not histories:
        print("No matching histories found.")
        return

    vae = WorldForgeVAE()
    metrics = []
    mismatches = 0

    random.seed(42)

    # Temporary images are deleted automatically afterward.
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        check_path = temp / "check.png"
        left_path = temp / "left.png"
        right_path = temp / "right.png"

        for episode in range(NUM_EPISODES):
            # Reproduce the original random sequence.
            robot, direction, obj = create_starting_position()
            holding = False

            if episode not in histories:
                continue

            # Replay the first two actions to reach frame 02.
            for action, amount in ACTIONS[:2]:
                robot, direction, obj, holding = execute_action(
                    robot, direction, obj, holding,
                    action, amount,
                )

            draw_warehouse(
                robot, direction, obj, holding, check_path
            )

            original = FRAMES / (
                f"episode_{episode:03d}_frame_02.png"
            )

            with Image.open(original) as a:
                with Image.open(check_path) as b:
                    same = (
                        a.size == b.size
                        and ImageChops.difference(
                            a.convert("RGB"),
                            b.convert("RGB"),
                        ).getbbox() is None
                    )

            if not same:
                mismatches += 1
                continue

            # Generate both outcomes from the same state.
            left_state = execute_action(
                robot, direction, obj, holding,
                "TURN_LEFT", 0,
            )
            right_state = execute_action(
                robot, direction, obj, holding,
                "TURN_RIGHT", 0,
            )

            draw_warehouse(*left_state, left_path)
            draw_warehouse(*right_state, right_path)

            targets = torch.cat([
                vae.encode_image(left_path),
                vae.encode_image(right_path),
            ], dim=0)

            sample = dataset[histories[episode]]
            history = sample["history"].unsqueeze(0)
            history = history.repeat(2, 1, 1, 1, 1)

            actions = torch.tensor(
                [left, right], dtype=torch.long
            )
            amounts = torch.zeros(2)

            with torch.no_grad():
                pred = model(history, actions, amounts)

            correct = F.mse_loss(pred, targets).item()
            swapped = F.mse_loss(
                pred, targets.flip(0)
            ).item()
            difference = F.mse_loss(
                pred[0], pred[1]
            ).item()

            metrics.append([correct, swapped, difference])

            print(
                f"Episode {episode:03d}: "
                f"correct={correct:.6f}, "
                f"swapped={swapped:.6f}"
            )

    print("\n========== PAIRED TURN RESULTS ==========")
    print("Evaluated episodes:", len(metrics))
    print("Reconstruction mismatches:", mismatches)

    if metrics:
        values = torch.tensor(metrics)
        correct, swapped, difference = values.mean(0).tolist()

        wins = int((values[:, 0] < values[:, 1]).sum())

        print(f"Correct-action MSE: {correct:.6f}")
        print(f"Swapped-action MSE: {swapped:.6f}")
        print(f"Prediction difference MSE: {difference:.6f}")
        print(f"Correct action wins: {wins}/{len(metrics)}")

        if correct < swapped:
            print("Correct actions have lower average error.")
        else:
            print("No average correct-action advantage.")
    else:
        print("No verified episodes evaluated.")


if __name__ == "__main__":
    main()