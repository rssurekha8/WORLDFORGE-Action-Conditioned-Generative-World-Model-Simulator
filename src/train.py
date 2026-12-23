
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from dataset import WorldForgeDataset
from model import ActionConditionedModel


ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "outputs"

# Keep the old checkpoint safe
MODEL_PATH = OUTPUT_DIR / "worldforge_quality.pth"

BATCH_SIZE = 16
EPOCHS = 50
LEARNING_RATE = 0.0005
SEED = 42

# Loss weights
MSE_WEIGHT = 0.2
L1_WEIGHT = 0.3
SSIM_WEIGHT = 0.5


class ImageQualityLoss(nn.Module):

    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()
        self.l1 = nn.L1Loss()

    def calculate_ssim(self, prediction, target):

        window_size = 7

        mu_x = F.avg_pool2d(
            prediction,
            window_size,
            stride=1,
            padding=window_size // 2
        )

        mu_y = F.avg_pool2d(
            target,
            window_size,
            stride=1,
            padding=window_size // 2
        )

        mu_x_sq = mu_x ** 2
        mu_y_sq = mu_y ** 2
        mu_xy = mu_x * mu_y

        sigma_x_sq = (
            F.avg_pool2d(
                prediction ** 2,
                window_size,
                stride=1,
                padding=window_size // 2
            ) - mu_x_sq
        ).clamp_min(0)

        sigma_y_sq = (
            F.avg_pool2d(
                target ** 2,
                window_size,
                stride=1,
                padding=window_size // 2
            ) - mu_y_sq
        ).clamp_min(0)

        sigma_xy = (
            F.avg_pool2d(
                prediction * target,
                window_size,
                stride=1,
                padding=window_size // 2
            ) - mu_xy
        )

        c1 = 0.01 ** 2
        c2 = 0.03 ** 2

        numerator = (
            (2 * mu_xy + c1)
            * (2 * sigma_xy + c2)
        )

        denominator = (
            (mu_x_sq + mu_y_sq + c1)
            * (sigma_x_sq + sigma_y_sq + c2)
        )

        ssim_map = numerator / (denominator + 1e-8)

        return ssim_map.mean()

    def forward(self, prediction, target):

        mse_loss = self.mse(prediction, target)
        l1_loss = self.l1(prediction, target)

        ssim_value = self.calculate_ssim(
            prediction,
            target
        )

        ssim_loss = 1.0 - ssim_value

        total_loss = (
            MSE_WEIGHT * mse_loss
            + L1_WEIGHT * l1_loss
            + SSIM_WEIGHT * ssim_loss
        )

        return total_loss, mse_loss, l1_loss, ssim_loss


def train():

    random.seed(SEED)
    torch.manual_seed(SEED)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    device = torch.device("cpu")

    print("World Forge image quality training")
    print("Training device:", device)

    dataset = WorldForgeDataset()

    # Episode-level train/validation split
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

    if not train_indices or not validation_indices:
        raise ValueError(
            "Training or validation dataset is empty."
        )

    train_dataset = Subset(dataset, train_indices)
    validation_dataset = Subset(dataset, validation_indices)

    print("Total images:", len(dataset))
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

    model = ActionConditionedModel(
        num_actions=5
    ).to(device)

    criterion = ImageQualityLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=5
    )

    best_validation_loss = float("inf")

    print("\nLoss configuration:")
    print("MSE weight:", MSE_WEIGHT)
    print("L1 weight:", L1_WEIGHT)
    print("SSIM weight:", SSIM_WEIGHT)

    print("\nStarting training...\n")

    for epoch in range(EPOCHS):

        # -------------------------
        # TRAINING
        # -------------------------

        model.train()

        train_totals = [0.0, 0.0, 0.0, 0.0]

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

            loss, mse, l1, ssim = criterion(
                prediction,
                target
            )

            loss.backward()
            optimizer.step()

            values = [loss, mse, l1, ssim]

            for i, value in enumerate(values):
                train_totals[i] += value.item()

        train_averages = [
            value / len(train_loader)
            for value in train_totals
        ]

        # -------------------------
        # VALIDATION
        # -------------------------

        model.eval()

        validation_totals = [0.0, 0.0, 0.0, 0.0]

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

                loss, mse, l1, ssim = criterion(
                    prediction,
                    target
                )

                values = [loss, mse, l1, ssim]

                for i, value in enumerate(values):
                    validation_totals[i] += value.item()

        validation_averages = [
            value / len(validation_loader)
            for value in validation_totals
        ]

        average_validation_loss = validation_averages[0]

        scheduler.step(average_validation_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train: {train_averages[0]:.5f} "
            f"Val: {validation_averages[0]:.5f} "
            f"MSE: {validation_averages[1]:.5f} "
            f"L1: {validation_averages[2]:.5f} "
            f"SSIM Loss: {validation_averages[3]:.5f} "
            f"LR: {current_lr:.6f}"
        )

        # -------------------------
        # SAVE BEST MODEL
        # -------------------------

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
                        "DROP_OBJECT": 4
                    },

                    "epochs": epoch + 1,
                    "validation_loss": best_validation_loss,

                    "loss_function": "MSE + L1 + SSIM",
                    "image_size": 64
                },
                MODEL_PATH
            )

            print("  Best quality checkpoint saved!")

    print("\nTraining completed!")
    print("Best validation loss:", best_validation_loss)
    print("Saved model:", MODEL_PATH)


if __name__ == "__main__":
    train()
