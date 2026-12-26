
from pathlib import Path

import torch
import numpy as np
from PIL import Image

from model import ResidualActionConditionedModel
from dataset import ACTION_TO_ID


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

INPUT_IMAGE = (
    ROOT / "data" / "frames" /
    "episode_000_frame_00.png"
)

MODEL_PATH = (
    ROOT / "outputs" /
    "worldforge_residual.pth"
)

OUTPUT_DIR = (
    ROOT / "outputs" /
    "generated_sequence"
)

IMAGE_SIZE = 64
NUM_FRAMES = 30

DEVICE = torch.device("cpu")


# Seven-action pattern from episode 0
ACTION_SEQUENCE = [
    ("MOVE_FORWARD", 2),
    ("PICK_OBJECT", 0),
    ("TURN_RIGHT", 0),
    ("MOVE_FORWARD", 1),
    ("TURN_LEFT", 0),
    ("MOVE_FORWARD", 1),
    ("DROP_OBJECT", 0),
]


# ==========================================
# LOAD RESIDUAL V2 MODEL
# ==========================================

def load_residual_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )

    model = ResidualActionConditionedModel(
        num_actions=len(ACTION_TO_ID)
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    if isinstance(checkpoint, dict):
        state_dict = checkpoint.get(
            "model_state_dict",
            checkpoint.get("state_dict", checkpoint)
        )
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)

    model.to(DEVICE)
    model.eval()

    print("Residual V2 model loaded successfully!")
    print("Checkpoint:", MODEL_PATH)

    return model


# ==========================================
# LOAD INPUT IMAGE
# ==========================================

def load_image(image_path):

    image = Image.open(image_path).convert("RGB")

    image = image.resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    )

    image_array = np.asarray(
        image,
        dtype=np.float32
    ) / 255.0

    image_tensor = torch.from_numpy(
        image_array
    ).permute(2, 0, 1)

    return image_tensor.unsqueeze(0)


# ==========================================
# CONVERT TENSOR TO IMAGE
# ==========================================

def tensor_to_image(tensor):

    image_array = (
        tensor.squeeze(0)
        .detach()
        .cpu()
        .clamp(0, 1)
        .permute(1, 2, 0)
        .numpy() * 255
    ).round().astype("uint8")

    return Image.fromarray(image_array)

def test_action_responsiveness(model, initial_frame):

    print("\nTesting Residual V2 action responsiveness...\n")

    action_outputs = {}

    with torch.no_grad():

        for action_name, action_id in ACTION_TO_ID.items():

            action_tensor = torch.tensor(
                [action_id],
                dtype=torch.long,
                device=DEVICE
            )

            amount_tensor = torch.tensor(
                [1.0],
                dtype=torch.float32,
                device=DEVICE
            )

            prediction = model(
                initial_frame,
                action_tensor,
                amount_tensor
            )

            action_outputs[action_name] = prediction

            image = tensor_to_image(prediction)

            image.save(
                OUTPUT_DIR / f"action_test_{action_name}.png"
            )

            difference = torch.mean(
                torch.abs(prediction - initial_frame)
            ).item()

            print(
                f"{action_name:<15} | "
                f"Difference: {difference:.8f}"
            )

    print("\nAction responsiveness test completed!")

    print("\nPAIRWISE ACTION DIFFERENCES")
    print("-" * 55)

    action_names = list(action_outputs.keys())

    for i in range(len(action_names)):
        for j in range(i + 1, len(action_names)):

            action_a = action_names[i]
            action_b = action_names[j]

            difference = torch.mean(
                torch.abs(
                    action_outputs[action_a] -
                    action_outputs[action_b]
                )
            ).item()

            print(
                f"{action_a:<15} vs "
                f"{action_b:<15} : {difference:.8f}"
            )


    return action_outputs


# ==========================================
# GENERATE AUTOREGRESSIVE SEQUENCE
# ==========================================


def generate_sequence():

    if not INPUT_IMAGE.exists():
        raise FileNotFoundError(
            f"Input image not found: {INPUT_IMAGE}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    model = load_residual_model()

    current_frame = load_image(
        INPUT_IMAGE
    ).to(DEVICE)

    # Test all actions using the same original frame
    test_action_responsiveness(
        model,
        current_frame
    )

    generated_images = []

    # Save initial frame
    initial_image = tensor_to_image(
        current_frame
    )

    initial_image.save(
        OUTPUT_DIR / "frame_000.png"
    )

    generated_images.append(initial_image)

    print("\nStarting Residual V2 autoregressive generation...")
    print(f"Total prediction frames: {NUM_FRAMES}\n")

    # ======================================
    # FRAME GENERATION LOOP
    # ======================================

    with torch.no_grad():

        for step in range(1, NUM_FRAMES + 1):

            action_name, amount = ACTION_SEQUENCE[
                (step - 1) % len(ACTION_SEQUENCE)
            ]

            action_tensor = torch.tensor(
                [ACTION_TO_ID[action_name]],
                dtype=torch.long,
                device=DEVICE
            )

            amount_tensor = torch.tensor(
                [amount],
                dtype=torch.float32,
                device=DEVICE
            )

            # Predict next frame
            prediction = model(
                current_frame,
                action_tensor,
                amount_tensor
            )

            # Feed predicted frame into next step
            current_frame = prediction.clamp(0, 1)

            result_image = tensor_to_image(
                current_frame
            )

            output_path = (
                OUTPUT_DIR /
                f"frame_{step:03d}.png"
            )

            result_image.save(output_path)

            generated_images.append(result_image)

            print(
                f"Frame {step:02d}/{NUM_FRAMES} | "
                f"Action: {action_name:<13} | "
                f"Amount: {amount}"
            )

    # ======================================
    # CREATE ANIMATED GIF
    # ======================================

    gif_path = (
        OUTPUT_DIR /
        "worldforge_residual_30_frames.gif"
    )

    generated_images[0].save(
        gif_path,
        save_all=True,
        append_images=generated_images[1:],
        duration=250,
        loop=0
    )

    # ======================================
    # COMPLETION
    # ======================================

    print("\n" + "=" * 55)
    print("RESIDUAL V2 GENERATION COMPLETED!")
    print("=" * 55)

    print("Model: Residual V2")
    print("Generated predictions:", NUM_FRAMES)

    print(
        "Total images including initial frame:",
        len(generated_images)
    )

    print("Output directory:", OUTPUT_DIR)
    print("Animation:", gif_path)


if __name__ == "__main__":
    generate_sequence()
