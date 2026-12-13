
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from dataset import WorldForgeDataset
from model import ActionConditionedModel


ROOT = Path(__file__).resolve().parent.parent

OUTPUT_DIR = ROOT / "outputs"
MODEL_PATH = OUTPUT_DIR / "worldforge_improved.pth"

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001

SEED = 42


def train():

    random.seed(SEED)
    torch.manual_seed(SEED)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    device = torch.device("cpu")

    print("Training device:", device)

    # Load dataset
    dataset = WorldForgeDataset()

    # Split by episode, not by individual image pair
    episode_ids = dataset.episode_ids.copy()

    random.shuffle(episode_ids)

    split_index = int(0.8 * len(episode_ids))

    train_episodes = set(
        episode_ids[:split_index]
    )

    validation_episodes = set(
        episode_ids[split_index:]
    )

    train_indices = [
        index
        for index, sample in enumerate(dataset.samples)
        if int(sample["episode_id"]) in train_episodes
    ]

    validation_indices = [
        index
        for index, sample in enumerate(dataset.samples)
        if int(sample["episode_id"]) in validation_episodes
    ]

    train_dataset = Subset(
        dataset,
        train_indices
    )

    validation_dataset = Subset(
        dataset,
        validation_indices
    )

    print("Training episodes:", len(train_episodes))
    print("Validation episodes:", len(validation_episodes))
    print("Training pairs:", len(train_dataset))
    print("Validation pairs:", len(validation_dataset))

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # Create model
    model = ActionConditionedModel(
        num_actions=5
    ).to(device)

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_validation_loss = float("inf")

    print("\nStarting improved WorldForge training...\n")

    for epoch in range(EPOCHS):

        # -----------------------------
        # TRAINING
        # -----------------------------

        model.train()

        total_train_loss = 0.0

        for current, action, amount, target, episode in train_loader:

            current = current.to(device)
            action = action.to(device)
            amount = amount.to(device)
            target = target.to(device)

            optimizer.zero_grad()

            prediction = model(
                current,
                action,
                amount
            )

            loss = criterion(
                prediction,
                target
            )

            loss.backward()

            optimizer.step()

            total_train_loss += loss.item()

        average_train_loss = (
            total_train_loss / len(train_loader)
        )

        # -----------------------------
        # VALIDATION
        # -----------------------------

        model.eval()

        total_validation_loss = 0.0

        with torch.no_grad():

            for current, action, amount, target, episode in validation_loader:

                current = current.to(device)
                action = action.to(device)
                amount = amount.to(device)
                target = target.to(device)

                prediction = model(
                    current,
                    action,
                    amount
                )

                loss = criterion(
                    prediction,
                    target
                )

                total_validation_loss += loss.item()

        average_validation_loss = (
            total_validation_loss / len(validation_loader)
        )

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {average_train_loss:.6f} "
            f"Validation Loss: {average_validation_loss:.6f}"
        )

        # Save best checkpoint
        if average_validation_loss < best_validation_loss:

            best_validation_loss = average_validation_loss

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "action_to_id": {
                        "MOVE_FORWARD": 0,
                        "TURN_LEFT": 1,
                        "TURN_RIGHT": 2,
                        "PICK_OBJECT": 3,
                        "DROP_OBJECT": 4,
                    },
                    "epochs": epoch + 1,
                    "validation_loss": best_validation_loss,
                },
                MODEL_PATH
            )

    print("\nTraining completed!")
    print("Best validation loss:", best_validation_loss)
    print("Best model saved at:", MODEL_PATH)


if __name__ == "__main__":
    train()
