
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from dataset import WorldForgeDataset, ACTION_TO_ID
from model import ActionConditionedModel


# Project paths
ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "outputs" / "worldforge_improved.pth"
OUTPUT_PATH = ROOT / "outputs" / "action_evaluation.png"

DEVICE = torch.device("cpu")

# Load dataset
dataset = WorldForgeDataset()

# Load trained model
checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model = ActionConditionedModel(num_actions=5)
model.load_state_dict(checkpoint["model_state_dict"])
model.to(DEVICE)
model.eval()

# Recreate the same episode split used during training
episode_ids = dataset.episode_ids.copy()
random.Random(42).shuffle(episode_ids)

split_index = int(0.8 * len(episode_ids))
validation_episodes = set(episode_ids[split_index:])

# Collect one validation example for each action
action_examples = {}

action_totals = {
    action: {"mse": 0.0, "mae": 0.0, "count": 0}
    for action in ACTION_TO_ID
}

with torch.no_grad():

    for index in range(len(dataset)):

        current, action, amount, target, episode_id = dataset[index]

        episode_number = int(episode_id.item())

        # Evaluate only validation episodes
        if episode_number not in validation_episodes:
            continue

        action_id = int(action.item())

        action_name = next(
            name for name, value in ACTION_TO_ID.items()
            if value == action_id
        )

        current_batch = current.unsqueeze(0).to(DEVICE)
        action_batch = action.unsqueeze(0).to(DEVICE)
        amount_batch = amount.unsqueeze(0).to(DEVICE)

        target_batch = target.unsqueeze(0).to(DEVICE)

        prediction = model(
            current_batch,
            action_batch,
            amount_batch
        )

        mse = torch.mean((prediction - target_batch) ** 2).item()
        mae = torch.mean(torch.abs(prediction - target_batch)).item()

        action_totals[action_name]["mse"] += mse
        action_totals[action_name]["mae"] += mae
        action_totals[action_name]["count"] += 1

        # Save the first example of each action
        if action_name not in action_examples:
            action_examples[action_name] = {
                "current": current,
                "prediction": prediction.squeeze(0).cpu(),
                "actual": target,
                "amount": float(amount.item()),
                "episode": episode_number
            }


# Create comparison image
panel_width = 192
panel_height = 192
label_height = 35
row_height = panel_height + label_height

action_names = list(ACTION_TO_ID.keys())

comparison = Image.new(
    "RGB",
    (panel_width * 3, row_height * len(action_names)),
    "white"
)

draw = ImageDraw.Draw(comparison)

def tensor_to_image(tensor):
    array = tensor.detach().cpu().numpy()
    array = np.transpose(array, (1, 2, 0))
    array = np.clip(array * 255, 0, 255).astype(np.uint8)

    image = Image.fromarray(array)
    return image.resize((panel_width, panel_height))


for row, action_name in enumerate(action_names):

    if action_name not in action_examples:
        print("No validation example found for:", action_name)
        continue

    example = action_examples[action_name]

    images = [
        tensor_to_image(example["current"]),
        tensor_to_image(example["prediction"]),
        tensor_to_image(example["actual"])
    ]

    labels = ["Current", "Predicted", "Actual"]

    for column in range(3):

        x = column * panel_width
        y = row * row_height

        comparison.paste(images[column], (x, y))

        draw.text(
            (x + 5, y + panel_height + 8),
            labels[column],
            fill="black"
        )

    print(
        f"{action_name}: "
        f"Amount={example['amount']}, "
        f"Episode={example['episode']}"
    )


OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
comparison.save(OUTPUT_PATH)

# Print evaluation metrics
print("\nWORLD FORGE ACTION EVALUATION")
print("-" * 45)

for action_name, values in action_totals.items():

    count = values["count"]

    if count == 0:
        print(f"{action_name}: No validation samples")
        continue

    average_mse = values["mse"] / count
    average_mae = values["mae"] / count

    print(f"\nAction: {action_name}")
    print(f"Validation samples: {count}")
    print(f"Average MSE: {average_mse:.6f}")
    print(f"Average MAE: {average_mae:.6f}")

print("\nEvaluation completed successfully!")
print("Comparison image:", OUTPUT_PATH)
