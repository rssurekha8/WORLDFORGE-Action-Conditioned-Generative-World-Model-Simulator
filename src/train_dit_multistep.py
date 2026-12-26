
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader

from action_conditioned_dit import ActionConditionedDiT
from latent_sequence_dataset import LatentSequenceDataset

ROOT = Path(__file__).resolve().parent.parent

BASELINE = ROOT / "outputs/worldforge_latent_foreground.pth"
OUTPUT = ROOT / "outputs/worldforge_latent_multistep.pth"

EPOCHS = 20
BATCH_SIZE = 8
LEARNING_RATE = 0.00005
ROLLOUT_STEPS = 3
FOREGROUND_BOOST = 8.0
SEED = 42


def make_mask(path):
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB")).astype(np.int16)

    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]

    blue = (b > r + 35) & (b > g + 15)
    orange = (
        (r >= 205) & (g >= 125) & (g <= 195)
        & (b < 100) & (r > g + 25)
    )

    mask = torch.from_numpy(
        (blue | orange).astype(np.float32)
    )[None, None]

    mask = F.max_pool2d(
        mask, kernel_size=5, stride=1, padding=2
    )
    mask = F.adaptive_max_pool2d(mask, (32, 32))

    return mask.squeeze(0)


class MultiStepDataset(Dataset):
    def __init__(self, split, checkpoint):
        self.base = LatentSequenceDataset(sequence_length=3)

        self.latents = torch.load(
            ROOT / "outputs/latents/worldforge_latents.pt",
            map_location="cpu",
            weights_only=True,
        )

        with open(
            ROOT / "data/actions.csv",
            newline="",
            encoding="utf-8-sig",
        ) as f:
            self.rows = list(csv.DictReader(f))

        self.lookup = defaultdict(list)

        for i, row in enumerate(self.rows):
            key = (row["episode_id"], row["current_frame"])
            self.lookup[key].append(i)

        episodes = set(
            int(e) for e in checkpoint[
                f"{split}_episodes"
            ]
        )

        self.samples = []
        self.mask_cache = {}

        for history_chain in self.base.samples:
            last = history_chain[-1]
            episode = int(self.rows[last]["episode_id"])

            if episode not in episodes:
                continue

            rollout = [last]
            valid = True

            while len(rollout) < ROLLOUT_STEPS:
                previous = rollout[-1]
                row = self.rows[previous]

                key = (row["episode_id"], row["next_frame"])
                candidates = self.lookup.get(key, [])

                next_index = next(
                    (
                        j for j in candidates
                        if torch.allclose(
                            self.latents["next_latents"][previous],
                            self.latents["current_latents"][j],
                            atol=1e-5,
                            rtol=1e-4,
                        )
                    ),
                    None,
                )

                if next_index is None:
                    valid = False
                    break

                rollout.append(next_index)

            if valid:
                self.samples.append(
                    (history_chain, rollout)
                )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        history_chain, rollout = self.samples[index]

        history = self.latents["current_latents"][
            list(history_chain)
        ]

        actions = self.latents["actions"][rollout]
        amounts = self.latents["amounts"][rollout]
        targets = self.latents["next_latents"][rollout]

        masks = []

        for i in rollout:
            name = self.rows[i]["next_frame"]

            if name not in self.mask_cache:
                self.mask_cache[name] = make_mask(
                    ROOT / "data/frames" / name
                )

            masks.append(self.mask_cache[name])

        return {
            "history": history,
            "actions": actions,
            "amounts": amounts,
            "targets": targets,
            "masks": torch.stack(masks),
        }


def run_epoch(model, loader, optimizer=None):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_mse = 0.0
    count = 0

    for batch in loader:
        history = batch["history"]
        actions = batch["actions"]
        amounts = batch["amounts"]
        targets = batch["targets"]
        masks = batch["masks"]

        if training:
            optimizer.zero_grad()

        loss_total = 0.0
        mse_total = 0.0

        with torch.set_grad_enabled(training):
            for step in range(ROLLOUT_STEPS):
                prediction = model(
                    history,
                    actions[:, step],
                    amounts[:, step],
                )

                target = targets[:, step]
                mask = masks[:, step]

                squared = (prediction - target).square()
                weights = 1.0 + FOREGROUND_BOOST * mask

                loss = (
                    (squared * weights).sum()
                    / (weights.sum() * squared.shape[1])
                )

                loss_total = loss_total + loss / ROLLOUT_STEPS
                mse_total += squared.detach().mean().item()

                history = torch.cat(
                    [history[:, 1:], prediction.unsqueeze(1)],
                    dim=1,
                )

            if not torch.isfinite(loss_total):
                raise ValueError("Non-finite training loss.")

            if training:
                loss_total.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0
                )

                optimizer.step()

        size = history.shape[0]
        total_loss += loss_total.item() * size
        total_mse += (
            mse_total / ROLLOUT_STEPS
        ) * size
        count += size

    return total_loss / count, total_mse / count


def main():
    torch.manual_seed(SEED)

    checkpoint = torch.load(
        BASELINE,
        map_location="cpu",
        weights_only=True,
    )

    train_data = MultiStepDataset("train", checkpoint)
    val_data = MultiStepDataset("validation", checkpoint)

    if not len(train_data) or not len(val_data):
        raise ValueError(
            "Insufficient consecutive transitions for multi-step training."
        )

    print("Training sequences:", len(train_data))
    print("Validation sequences:", len(val_data))
    print("Autoregressive steps:", ROLLOUT_STEPS)

    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    val_loader = DataLoader(
        val_data,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    model = ActionConditionedDiT(
        **checkpoint["model_config"]
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    best_loss = float("inf")

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_mse = run_epoch(
            model, train_loader, optimizer
        )

        val_loss, val_mse = run_epoch(
            model, val_loader
        )

        print(
            f"Epoch {epoch:02d}/{EPOCHS} "
            f"Train={train_loss:.6f} "
            f"Train MSE={train_mse:.6f} "
            f"Val={val_loss:.6f} "
            f"Val MSE={val_mse:.6f}"
        )

        if val_loss < best_loss:
            best_loss = val_loss

            updated = dict(checkpoint)
            updated.update({
                "model_state_dict": model.state_dict(),
                "training_type": "autoregressive_multistep",
                "rollout_steps": ROLLOUT_STEPS,
                "epoch": epoch,
                "validation_loss": val_loss,
                "validation_full_mse": val_mse,
            })

            torch.save(updated, OUTPUT)
            print("  Best checkpoint saved.")

    print("\nMULTI-STEP TRAINING COMPLETE")
    print("Best validation loss:", best_loss)
    print("Checkpoint:", OUTPUT)


if __name__ == "__main__":
    main()
