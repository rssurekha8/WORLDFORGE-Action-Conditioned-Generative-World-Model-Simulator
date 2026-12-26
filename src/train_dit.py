import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from action_conditioned_dit import ActionConditionedDiT
from latent_sequence_dataset import LatentSequenceDataset


ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "outputs" / "worldforge_latent_transformer.pth"

SEED = 42
BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.0003


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    count = 0

    with torch.set_grad_enabled(training):
        for batch in loader:
            history = batch["history"].to(device)
            action = batch["action"].to(device)
            amount = batch["amount"].to(device)
            target = batch["target"].to(device)

            if training:
                optimizer.zero_grad()

            prediction = model(history, action, amount)
            loss = F.mse_loss(prediction, target)

            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=1.0
                )
                optimizer.step()

            total_loss += loss.item() * history.size(0)
            count += history.size(0)

    return total_loss / count


def train():
    random.seed(SEED)
    torch.manual_seed(SEED)

    device = torch.device("cpu")
    dataset = LatentSequenceDataset(sequence_length=3)

    data = torch.load(
        ROOT / "outputs/latents/worldforge_latents.pt",
        map_location="cpu",
        weights_only=True,
    )

    episode_ids = data["episode_ids"].tolist()
    sequence_episodes = [
        episode_ids[chain[-1]] for chain in dataset.samples
    ]

    episodes = sorted(set(sequence_episodes))
    random.shuffle(episodes)

    if len(episodes) < 2:
        raise ValueError("At least two episodes are required")

    split = max(1, min(int(0.8 * len(episodes)), len(episodes) - 1))
    train_episodes = set(episodes[:split])
    val_episodes = set(episodes[split:])

    train_indices = [
        i for i, ep in enumerate(sequence_episodes)
        if ep in train_episodes
    ]
    val_indices = [
        i for i, ep in enumerate(sequence_episodes)
        if ep in val_episodes
    ]

    train_loader = DataLoader(
        Subset(dataset, train_indices),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    val_loader = DataLoader(
        Subset(dataset, val_indices),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    print("Device:", device)
    print("Training episodes:", len(train_episodes))
    print("Validation episodes:", len(val_episodes))
    print("Training samples:", len(train_indices))
    print("Validation samples:", len(val_indices))

    model = ActionConditionedDiT(
        num_actions=len(dataset.action_to_id)
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")

    for epoch in range(EPOCHS):
        train_loss = run_epoch(model, train_loader, device, optimizer)
        val_loss = run_epoch(model, val_loader, device)
        scheduler.step(val_loss)

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train MSE: {train_loss:.6f} "
            f"Val MSE: {val_loss:.6f}"
        )

        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "action_to_id": dataset.action_to_id,
                    "model_config": {
                        "num_actions": len(dataset.action_to_id),
                        "sequence_length": 3,
                    },
                    "epoch": epoch + 1,
                    "validation_loss": best_loss,
                    "train_episodes": sorted(train_episodes),
                    "validation_episodes": sorted(val_episodes),
                    "architecture": "ActionConditionedDiT",
                    "training_type": "deterministic_latent_prediction",
                },
                MODEL_PATH,
            )
            print("  Best checkpoint saved!")

    print("Training completed.")
    print("Best validation MSE:", best_loss)
    print("Saved:", MODEL_PATH)


if __name__ == "__main__":
    train()