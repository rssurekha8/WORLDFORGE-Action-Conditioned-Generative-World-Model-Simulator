from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torchvision.transforms.functional import to_pil_image

from action_conditioned_dit import ActionConditionedDiT
from latent_sequence_dataset import LatentSequenceDataset
from vae_encoder import WorldForgeVAE

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "outputs" / "rollout_test_multistep"


@torch.no_grad()
def main():
    checkpoint = torch.load(
        ROOT / "outputs/worldforge_latent_multistep.pth",
        map_location="cpu",
        weights_only=True,
    )

    model = ActionConditionedDiT(
        **checkpoint["model_config"]
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    dataset = LatentSequenceDataset(sequence_length=3)
    latents = torch.load(
        ROOT / "outputs/latents/worldforge_latents.pt",
        map_location="cpu",
        weights_only=True,
    )

    val_episodes = set(
        int(e) for e in checkpoint["validation_episodes"]
    )

    index = next(
        (
            i for i, chain in enumerate(dataset.samples)
            if int(latents["episode_ids"][chain[-1]])
            in val_episodes
        ),
        None,
    )

    if index is None:
        raise ValueError("No validation history found.")

    episode = int(
        latents["episode_ids"][dataset.samples[index][-1]]
    )
    history = dataset[index]["history"].unsqueeze(0)

    # 30 actions, including turns in both directions.
    action_plan = [
        ("MOVE_FORWARD", 1),
        ("TURN_RIGHT", 0),
        ("MOVE_FORWARD", 1),
        ("TURN_LEFT", 0),
        ("MOVE_FORWARD", 1),
        ("TURN_LEFT", 0),
    ] * 5

    mapping = checkpoint["action_to_id"]
    vae = WorldForgeVAE()

    output_dir = OUTPUT / f"episode_{episode:03d}"
    output_dir.mkdir(parents=True, exist_ok=True)

    def save_latent(latent, filename):
        decoded = vae.decode_latent(latent)
        image = to_pil_image(decoded[0].clamp(0, 1))
        image.save(output_dir / filename)
        return image

    # Save the three real starting frames for comparison.
    previews = []
    for i in range(3):
        image = save_latent(
            history[:, i], f"seed_{i:02d}.png"
        )
        previews.append((f"Seed {i}", image))

    for step, (action, amount) in enumerate(
        action_plan, start=1
    ):
        action_tensor = torch.tensor(
            [mapping[action]], dtype=torch.long
        )
        amount_tensor = torch.tensor(
            [float(amount)], dtype=torch.float32
        )

        
        prediction = model(
            history, action_tensor, amount_tensor
        )

        latent_change = (
            prediction - history[:, -1]
        ).square().mean().sqrt().item()

        channel_std = prediction.std(
            dim=(-2, -1)
        ).squeeze(0)

        print(
            f"Step {step:02d} | "
            f"Latent change={latent_change:.4f} | "
            f"Channel std={channel_std.tolist()}"
        )

        print(
            f"Step {step:02d} | "
            f"Mean={prediction.mean().item():.4f} | "
            f"Std={prediction.std().item():.4f} | "
            f"Min={prediction.min().item():.4f} | "
            f"Max={prediction.max().item():.4f}"
        )


        if not torch.isfinite(prediction).all():
            raise ValueError(
                f"Non-finite prediction at step {step}"
            )

        image = save_latent(
            prediction, f"pred_{step:02d}.png"
        )
        if step in [1, 5, 10, 15, 20, 25, 30]:
           print(
        f"Saved diagnostic frame: pred_{step:02d}.png"
    )
        previews.append((f"{step}: {action}", image))

        # Drop the oldest frame and append the prediction.
        history = torch.cat(
            [history[:, 1:], prediction.unsqueeze(1)],
            dim=1,
        )

        print(f"Step {step:02d}: {action}")

    # Create a contact sheet of the seed and predicted frames.
    tile = 256
    label_height = 24
    columns = 3
    rows = (len(previews) + columns - 1) // columns
    sheet = Image.new(
        "RGB",
        (columns * tile, rows * (tile + label_height)),
        "white",
    )
    draw = ImageDraw.Draw(sheet)

    for i, (label, image) in enumerate(previews):
        x = (i % columns) * tile
        y = (i // columns) * (tile + label_height)
        draw.text((x + 5, y + 4), label, fill="black")
        sheet.paste(image.resize((tile, tile)),
                    (x, y + label_height))

    sheet.save(output_dir / "contact_sheet.png")

    print("\nROLLOUT COMPLETE")
    print("Validation episode:", episode)
    print("Predicted frames:", len(action_plan))
    print("Output folder:", output_dir)


if __name__ == "__main__":
    main()