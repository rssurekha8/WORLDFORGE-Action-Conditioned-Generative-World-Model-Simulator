import csv
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torchvision.transforms.functional import to_pil_image

from action_conditioned_dit import ActionConditionedDiT
from latent_sequence_dataset import LatentSequenceDataset
from vae_encoder import WorldForgeVAE

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "outputs" / "one_step_visual"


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

    val_episodes = {
        int(e) for e in checkpoint["validation_episodes"]
    }

    # Select a held-out sample ending at frame 02.
    index = next(
        (
            i for i, chain in enumerate(dataset.samples)
            if int(latents["episode_ids"][chain[-1]])
            in val_episodes
            and rows[chain[-1]]["current_frame"]
            .endswith("_frame_02.png")
        ),
        None,
    )

    if index is None:
        raise ValueError("No matching validation sample.")

    chain = dataset.samples[index]
    row = rows[chain[-1]]
    episode = int(row["episode_id"])

    model = ActionConditionedDiT(
        **checkpoint["model_config"]
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    sample = dataset[index]

    prediction = model(
        sample["history"].unsqueeze(0),
        sample["action"].reshape(1),
        sample["amount"].reshape(1),
    )

    target = sample["target"].unsqueeze(0)

    if not torch.isfinite(prediction).all():
        raise ValueError("Non-finite prediction.")

    vae = WorldForgeVAE()

    def decode(latent):
        decoded = vae.decode_latent(latent)
        return to_pil_image(decoded[0].clamp(0, 1))

    original_path = (
        ROOT / "data/frames" / row["next_frame"]
    )

    with Image.open(original_path) as image:
        original = image.convert("RGB")

    reconstructed = decode(target)
    predicted = decode(prediction)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    original.save(OUTPUT / "original.png")
    reconstructed.save(OUTPUT / "vae_target.png")
    predicted.save(OUTPUT / "prediction.png")

    # Place the three images side by side.
    tile = 320
    label_height = 30

    sheet = Image.new(
        "RGB",
        (tile * 3, tile + label_height),
        "white",
    )
    draw = ImageDraw.Draw(sheet)

    panels = [
        ("Original next frame", original),
        ("VAE real target", reconstructed),
        ("Transformer prediction", predicted),
    ]

    for i, (label, image) in enumerate(panels):
        x = i * tile
        draw.text((x + 8, 8), label, fill="black")
        sheet.paste(
            image.resize((tile, tile)),
            (x, label_height),
        )

    sheet.save(OUTPUT / "comparison.png")

    mse = F.mse_loss(prediction, target).item()

    print("\nONE-STEP VISUAL TEST COMPLETE")
    print("Episode:", episode)
    print("Input frame:", row["current_frame"])
    print("Target frame:", row["next_frame"])
    print("Action:", row["action"])
    print(f"Latent MSE: {mse:.6f}")
    print("Comparison:", OUTPUT / "comparison.png")


if __name__ == "__main__":
    main()