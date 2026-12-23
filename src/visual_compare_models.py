
import os
import random
import torch
import numpy as np
from PIL import Image, ImageDraw
from collections import OrderedDict

from dataset import WorldForgeDataset, ACTION_TO_ID
from model import ActionConditionedModel, ResidualActionConditionedModel


# ==========================================
# CONFIGURATION
# ==========================================

DEVICE = torch.device("cpu")
SEED = 42

OUTPUT_DIR = "outputs/visual_comparison"
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODEL_PATHS = {
    "Improved": "outputs/worldforge_improved.pth",
    "Quality": "outputs/worldforge_quality.pth",
    "Residual V2": "outputs/worldforge_residual.pth"
}

ACTION_NAMES = {
    value: key for key, value in ACTION_TO_ID.items()
}


# ==========================================
# LOAD MODELS
# ==========================================

def load_model(model_class, path):

    model = model_class(num_actions=len(ACTION_TO_ID))

    checkpoint = torch.load(
        path,
        map_location=DEVICE,
        weights_only=True
    )

    state_dict = checkpoint.get(
        "model_state_dict",
        checkpoint.get("state_dict", checkpoint)
    ) if isinstance(checkpoint, dict) else checkpoint

    model.load_state_dict(state_dict)
    model.eval()

    print(f"Loaded: {path}")

    return model


def load_all_models():

    models = OrderedDict()

    models["Improved"] = load_model(
        ActionConditionedModel,
        MODEL_PATHS["Improved"]
    )

    models["Quality"] = load_model(
        ActionConditionedModel,
        MODEL_PATHS["Quality"]
    )

    models["Residual V2"] = load_model(
        ResidualActionConditionedModel,
        MODEL_PATHS["Residual V2"]
    )

    return models


# ==========================================
# GET VALIDATION SAMPLES
# ==========================================

def get_validation_indices(dataset):

    random.seed(SEED)

    episode_ids = list(dataset.episode_ids)
    random.shuffle(episode_ids)

    split_index = int(0.8 * len(episode_ids))
    validation_episodes = set(episode_ids[split_index:])

    indices = []

    for index in range(len(dataset)):

        sample = dataset[index]
        episode_id = int(sample[4].item()) if torch.is_tensor(
            sample[4]
        ) else int(sample[4])

        if episode_id in validation_episodes:
            indices.append(index)

    return indices


def select_action_samples(dataset, indices):

    selected = {}

    for index in indices:

        current, action, amount, target, episode = dataset[index]

        action_id = int(action.item())
        action_name = ACTION_NAMES[action_id]

        if action_name not in selected:
            selected[action_name] = index

        if len(selected) == len(ACTION_NAMES):
            break

    return selected


# ==========================================
# IMAGE CONVERSION
# ==========================================

def tensor_to_image(tensor):

    tensor = tensor.detach().cpu().clamp(0, 1)

    array = tensor.permute(1, 2, 0).numpy()
    array = (array * 255).round().astype(np.uint8)

    return Image.fromarray(array)


# ==========================================
# GENERATE PREDICTIONS
# ==========================================

def generate_predictions(models, dataset, selected):

    columns = [
        "Input",
        "Ground Truth",
        "Improved",
        "Quality",
        "Residual V2"
    ]

    rows = []

    with torch.no_grad():

        for action_name, index in selected.items():

            current, action, amount, target, episode = dataset[index]

            current_batch = current.unsqueeze(0).to(DEVICE)
            action_batch = action.reshape(1).to(DEVICE)
            amount_batch = amount.reshape(1).to(DEVICE)

            images = [
                tensor_to_image(current),
                tensor_to_image(target)
            ]

            for model_name, model in models.items():

                prediction = model(
                    current_batch,
                    action_batch,
                    amount_batch
                )

                images.append(
                    tensor_to_image(prediction[0])
                )

            rows.append((action_name, images))

            print(f"Generated prediction: {action_name}")

    return columns, rows


# ==========================================
# CREATE COMPARISON GRID
# ==========================================

def create_comparison_grid(columns, rows):

    image_size = 192
    label_height = 35
    row_label_width = 145

    total_width = row_label_width + len(columns) * image_size
    total_height = label_height + len(rows) * (image_size + label_height)

    grid = Image.new(
        "RGB",
        (total_width, total_height),
        "white"
    )

    draw = ImageDraw.Draw(grid)

    # Column headings
    for col, heading in enumerate(columns):

        x = row_label_width + col * image_size

        draw.text(
            (x + 8, 10),
            heading,
            fill="black"
        )

    # Image rows
    for row_index, (action_name, images) in enumerate(rows):

        y = label_height + row_index * (
            image_size + label_height
        )

        draw.text(
            (10, y + 85),
            action_name,
            fill="black"
        )

        for col, image in enumerate(images):

            x = row_label_width + col * image_size

            image = image.resize(
                (image_size, image_size),
                Image.Resampling.NEAREST
            )

            grid.paste(image, (x, y))

    output_path = os.path.join(
        OUTPUT_DIR,
        "three_model_visual_comparison.png"
    )

    grid.save(output_path)

    print("\nComparison image saved:")
    print(output_path)


# ==========================================
# SAVE INDIVIDUAL ACTION COMPARISONS
# ==========================================

def save_individual_images(rows):

    for action_name, images in rows:

        action_dir = os.path.join(
            OUTPUT_DIR,
            action_name
        )

        os.makedirs(action_dir, exist_ok=True)

        names = [
            "input.png",
            "ground_truth.png",
            "improved.png",
            "quality.png",
            "residual_v2.png"
        ]

        for name, image in zip(names, images):

            image.save(
                os.path.join(action_dir, name)
            )


# ==========================================
# MAIN
# ==========================================

def main():

    print("=" * 60)
    print("WORLD FORGE VISUAL MODEL COMPARISON")
    print("=" * 60)

    dataset = WorldForgeDataset()

    print(f"Dataset pairs: {len(dataset)}")

    validation_indices = get_validation_indices(dataset)

    print(f"Validation samples: {len(validation_indices)}")

    models = load_all_models()

    selected = select_action_samples(
        dataset,
        validation_indices
    )

    print("\nSelected validation examples:")

    for action_name in selected:
        print(f"- {action_name}")

    if len(selected) != len(ACTION_NAMES):
        raise RuntimeError(
            "Could not find a validation example for every action."
        )

    columns, rows = generate_predictions(
        models,
        dataset,
        selected
    )

    create_comparison_grid(columns, rows)
    save_individual_images(rows)

    print("\nVisual comparison completed!")
    print(f"Output folder: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
