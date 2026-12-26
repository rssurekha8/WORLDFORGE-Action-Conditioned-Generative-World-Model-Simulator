import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Subset

from action_conditioned_dit import ActionConditionedDiT
from latent_sequence_dataset import LatentSequenceDataset

ROOT = Path(__file__).resolve().parent.parent
BASELINE = ROOT / "outputs/worldforge_latent_transformer.pth"
OUTPUT = ROOT / "outputs/worldforge_latent_foreground.pth"

EPOCHS = 15
BATCH_SIZE = 16
LEARNING_RATE = 0.0001
FOREGROUND_BOOST = 8.0
SEED = 42


def make_mask(path):
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB")).astype(np.int16)

    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    blue = (b > r + 35) & (b > g + 15)

    # Orange object: narrow the color range to exclude brown shelves.
    orange = (
        (r >= 205) & (g >= 125) & (g <= 195)
        & (b < 100) & (r > g + 25)
    )

    mask = torch.from_numpy((blue | orange).astype(np.float32))
    mask = mask.unsqueeze(0).unsqueeze(0)

    # Include nearby edges and the robot's white direction arrow.
    mask = F.max_pool2d(mask, kernel_size=5, stride=1, padding=2)
    mask = F.adaptive_max_pool2d(mask, (32, 32))
    return mask.squeeze(0)


def run_epoch(model, loader, optimizer=None):
    training = optimizer is not None
    model.train(training)
    weighted_total = 0.0
    mse_total = 0.0
    count = 0

    with torch.set_grad_enabled(training):
        for batch in loader:
            if training:
                optimizer.zero_grad()

            prediction = model(
                batch["history"], batch["action"], batch["amount"]
            )
            squared_error = (prediction - batch["target"]).square()
            weights = 1.0 + FOREGROUND_BOOST * batch["mask"]

            # Broadcast the spatial mask across all latent channels.
            weighted_loss = (squared_error * weights).sum() / (
                weights.sum() * squared_error.shape[1]
            )

            if not torch.isfinite(weighted_loss):
                raise ValueError("Non-finite loss; stopping.")

            if training:
                weighted_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=1.0
                )
                optimizer.step()

            size = batch["history"].shape[0]
            weighted_total += weighted_loss.item() * size
            mse_total += squared_error.mean().item() * size
            count += size

    return weighted_total / count, mse_total / count


def main():
    torch.manual_seed(SEED)

    checkpoint = torch.load(
        BASELINE, map_location="cpu", weights_only=True
    )
    dataset = LatentSequenceDataset(sequence_length=3)

    with open(
        ROOT / "data/actions.csv",
        newline="",
        encoding="utf-8-sig",
    ) as f:
        rows = list(csv.DictReader(f))

    train_episodes = set(checkpoint["train_episodes"])
    val_episodes = set(checkpoint["validation_episodes"])

    if train_episodes & val_episodes:
        raise ValueError("Training and validation episodes overlap.")

    # Add masks to samples without modifying the original dataset.
    masks = {}
    train_indices = []
    val_indices = []

    for i, chain in enumerate(dataset.samples):
        row = rows[chain[-1]]
        episode = int(row["episode_id"])

        if episode in train_episodes:
            train_indices.append(i)
        elif episode in val_episodes:
            val_indices.append(i)
        else:
            continue

        name = row["next_frame"]
        if name not in masks:
            masks[name] = make_mask(ROOT / "data/frames" / name)

    if not train_indices or not val_indices:
        raise ValueError("Missing training or validation samples.")

    class MaskedDataset(torch.utils.data.Dataset):
        def __len__(self):
            return len(dataset)

        def __getitem__(self, i):
            sample = dataset[i]
            name = rows[dataset.samples[i][-1]]["next_frame"]
            sample["mask"] = masks[name]
            return sample

    masked = MaskedDataset()
    train_loader = DataLoader(
        Subset(masked, train_indices),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    val_loader = DataLoader(
        Subset(masked, val_indices),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    model = ActionConditionedDiT(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE
    )

    # Measure the baseline using the same validation loss.
    best_loss, baseline_mse = run_epoch(model, val_loader)
    print("Training samples:", len(train_indices))
    print("Validation samples:", len(val_indices))
    print(
        f"Baseline weighted val: {best_loss:.6f} | "
        f"Full val MSE: {baseline_mse:.6f}"
    )

    saved = False
    for epoch in range(1, EPOCHS + 1):
        train_loss, _ = run_epoch(model, train_loader, optimizer)
        val_loss, val_mse = run_epoch(model, val_loader)

        print(
            f"Epoch {epoch:02d}/{EPOCHS} "
            f"Train weighted={train_loss:.6f} "
            f"Val weighted={val_loss:.6f} "
            f"Val full MSE={val_mse:.6f}"
        )

        if val_loss < best_loss:
            best_loss = val_loss
            updated = dict(checkpoint)
            updated.update({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "validation_loss": val_loss,
                "validation_full_mse": val_mse,
                "training_type": "foreground_weighted_finetune",
                "foreground_boost": FOREGROUND_BOOST,
            })
            torch.save(updated, OUTPUT)
            saved = True
            print("  New best checkpoint saved.")

    print("\nTraining complete.")
    if saved:
        print("Saved:", OUTPUT)
        print("Best weighted validation loss:", best_loss)
    else:
        print("No improvement over baseline; no new checkpoint saved.")


if __name__ == "__main__":
    main()