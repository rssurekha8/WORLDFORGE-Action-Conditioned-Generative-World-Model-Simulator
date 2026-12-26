
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from dataset import WorldForgeDataset
from model import ResidualActionConditionedModel


ROOT = Path(__file__).resolve().parent.parent

OUTPUT_DIR = ROOT / "outputs"
MODEL_PATH = OUTPUT_DIR / "worldforge_residual.pth"

BATCH_SIZE = 16
EPOCHS = 50
LEARNING_RATE = 0.0005
SEED = 42

MSE_WEIGHT = 0.2
L1_WEIGHT = 0.3
SSIM_WEIGHT = 0.5


class ImageQualityLoss(nn.Module):

    def __init__(self):
        super().__init__()

        self.mse = nn.MSELoss()
        self.l1 = nn.L1Loss()

    def calculate_ssim(self, prediction, target):

        window = 7

        mu_x = F.avg_pool2d(
            prediction, window, 1, window // 2
        )

        mu_y = F.avg_pool2d(
            target, window, 1, window // 2
        )

        sigma_x = (
            F.avg_pool2d(
                prediction ** 2, window, 1, window // 2
            ) - mu_x ** 2
        ).clamp_min(0)

        sigma_y = (
            F.avg_pool2d(
                target ** 2, window, 1, window // 2
            ) - mu_y ** 2
        ).clamp_min(0)

        sigma_xy = (
            F.avg_pool2d(
                prediction * target, window, 1, window // 2
            ) - mu_x * mu_y
        )

        c1 = 0.01 ** 2
        c2 = 0.03 ** 2

        numerator = (
            (2 * mu_x * mu_y + c1)
            * (2 * sigma_xy + c2)
        )

        denominator = (
            (mu_x ** 2 + mu_y ** 2 + c1)
            * (sigma_x + sigma_y + c2)
        )

        return (
            numerator / (denominator + 1e-8)
        ).mean()

    def forward(self, prediction, target):

        mse = self.mse(prediction, target)
        l1 = self.l1(prediction, target)

        ssim_loss = 1 - self.calculate_ssim(
            prediction, target
        )

        total = (
            MSE_WEIGHT * mse
            + L1_WEIGHT * l1
            + SSIM_WEIGHT * ssim_loss
        )

        return total, mse, l1, ssim_loss


def train():

    random.seed(SEED)
    torch.manual_seed(SEED)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    device = torch.device("cpu")

    print("World Forge Residual Model V2 Training")
    print("Device:", device)

    dataset = WorldForgeDataset()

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
        i for i, sample in enumerate(dataset.samples)
        if int(sample["episode_id"]) in train_episodes
    ]

    validation_indices = [
        i for i, sample in enumerate(dataset.samples)
        if int(sample["episode_id"]) in validation_episodes
    ]

    train_dataset = Subset(dataset, train_indices)
    validation_dataset = Subset(dataset, validation_indices)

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

    model = ResidualActionConditionedModel(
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

    best_loss = float("inf")

    print("\nStarting residual model training...\n")

    for epoch in range(EPOCHS):

        # TRAIN
        model.train()

        train_loss = 0.0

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

            loss, _, _, _ = criterion(
                prediction,
                target
            )

            loss.backward()

            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # VALIDATE
        model.eval()

        validation_loss = 0.0
        validation_mse = 0.0
        validation_l1 = 0.0
        validation_ssim = 0.0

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

                validation_loss += loss.item()
                validation_mse += mse.item()
                validation_l1 += l1.item()
                validation_ssim += ssim.item()

        count = len(validation_loader)

        validation_loss /= count
        validation_mse /= count
        validation_l1 /= count
        validation_ssim /= count

        scheduler.step(validation_loss)

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train: {train_loss:.5f} "
            f"Val: {validation_loss:.5f} "
            f"MSE: {validation_mse:.5f} "
            f"L1: {validation_l1:.5f} "
            f"SSIM Loss: {validation_ssim:.5f}"
        )

        if validation_loss < best_loss:

            best_loss = validation_loss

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
                    "validation_loss": best_loss,
                    "loss_function": "MSE + L1 + SSIM",
                    "architecture": "ResidualActionConditionedModel",
                    "image_size": 64
                },
                MODEL_PATH
            )

            print("  Best residual checkpoint saved!")

    print("\nResidual training completed!")
    print("Best validation loss:", best_loss)
    print("Saved:", MODEL_PATH)


if __name__ == "__main__":
    train()
