import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter
from torchvision.transforms.functional import to_pil_image

from action_conditioned_dit import ActionConditionedDiT
from latent_sequence_dataset import LatentSequenceDataset
from vae_encoder import WorldForgeVAE

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "outputs" / "foreground_test"
SIZE = (256, 256)


def foreground_mask(original):
    rgb = np.asarray(original.convert("RGB")).astype(np.int16)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]

    blue = (b > r + 35) & (b > g + 15)
    orange = (r > b + 45) & (g > b + 20)
    mask = Image.fromarray(
        ((blue | orange) * 255).astype(np.uint8)
    )

    # Include nearby edges and the robot's white direction arrow.
    mask = mask.filter(ImageFilter.MaxFilter(9))
    return np.asarray(
        mask.resize(SIZE, Image.Resampling.NEAREST)
    ) > 0


def image_array(image):
    return np.asarray(image.convert("RGB")).astype(
        np.float32
    ) / 255.0


def errors(image, reference, mask):
    squared = (image_array(image) - reference) ** 2
    return (
        float(squared.mean()),
        float(squared[mask].mean()),
    )


@torch.no_grad()
def main():
    checkpoint = torch.load(
        ROOT / "outputs/worldforge_latent_transformer.pth",
        map_location="cpu",
        weights_only=True,
    )
    latents = torch.load(
        ROOT / "outputs/latents/worldforge_latents.pt",
        map_location="cpu",
        weights_only=True,
    )
    with open(
        ROOT / "data/actions.csv",
        newline="",
        encoding="utf-8-sig",
    ) as f:
        rows = list(csv.DictReader(f))

    dataset = LatentSequenceDataset(sequence_length=3)
    val = {int(e) for e in checkpoint["validation_episodes"]}

    selected = {}
    for i, chain in enumerate(dataset.samples):
        row = rows[chain[-1]]
        episode = int(row["episode_id"])
        if episode in val and row["current_frame"].endswith(
            "_frame_02.png"
        ):
            selected.setdefault(episode, i)

    selected = sorted(selected.items())[:5]
    if not selected:
        raise ValueError("No matching validation samples.")

    model = ActionConditionedDiT(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    vae = WorldForgeVAE()
    OUTPUT.mkdir(parents=True, exist_ok=True)

    def decode(latent):
        return to_pil_image(
            vae.decode_latent(latent)[0].clamp(0, 1)
        ).convert("RGB")

    sheet = Image.new(
        "RGB", (768, len(selected) * 290), "white"
    )
    draw = ImageDraw.Draw(sheet)
    scores = []

    for n, (episode, i) in enumerate(selected):
        row = rows[dataset.samples[i][-1]]
        sample = dataset[i]

        with Image.open(
            ROOT / "data/frames" / row["next_frame"]
        ) as image:
            original = image.convert("RGB")

        mask = foreground_mask(original)
        if not mask.any():
            raise ValueError(f"No foreground found: {episode}")

        original = original.resize(
            SIZE, Image.Resampling.BILINEAR
        )
        reference = image_array(original)

        prediction = model(
            sample["history"].unsqueeze(0),
            sample["action"].reshape(1),
            sample["amount"].reshape(1),
        )
        if not torch.isfinite(prediction).all():
            raise ValueError(f"Invalid prediction: {episode}")

        reconstructed = decode(sample["target"].unsqueeze(0))
        predicted = decode(prediction)

        vae_full, vae_fg = errors(
            reconstructed, reference, mask
        )
        pred_full, pred_fg = errors(
            predicted, reference, mask
        )
        scores.append([vae_full, vae_fg, pred_full, pred_fg])

        print(
            f"Episode {episode:03d} {row['action']}: "
            f"VAE full={vae_full:.6f} fg={vae_fg:.6f} | "
            f"Model full={pred_full:.6f} fg={pred_fg:.6f}"
        )

        for col, (label, image) in enumerate([
            ("Original", original),
            ("VAE target", reconstructed),
            ("Prediction", predicted),
        ]):
            x, y = col * 256, n * 290
            draw.text(
                (x + 5, y + 5),
                f"Ep {episode:03d} {label}",
                fill="black",
            )
            sheet.paste(image, (x, y + 28))

    sheet.save(OUTPUT / "comparison.png")
    mean = np.mean(scores, axis=0)
    print("\nAVERAGE PIXEL MSE")
    print(f"VAE:   full={mean[0]:.6f} fg={mean[1]:.6f}")
    print(f"Model: full={mean[2]:.6f} fg={mean[3]:.6f}")
    print("Episodes tested:", len(scores))
    print("Comparison:", OUTPUT / "comparison.png")


if __name__ == "__main__":
    main()