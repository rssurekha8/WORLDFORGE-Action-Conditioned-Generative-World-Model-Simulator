
import os
import csv
import random
import torch
import numpy as np
from collections import defaultdict

from dataset import WorldForgeDataset, ACTION_TO_ID
from model import ActionConditionedModel, ResidualActionConditionedModel


# --------------------------------
# Configuration
# --------------------------------

SEED = 42
DEVICE = torch.device("cpu")

OUTPUT_DIR = "outputs/all_models_comparison"
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODEL_PATHS = {
    "Improved": "outputs/worldforge_improved.pth",
    "Quality": "outputs/worldforge_quality.pth",
    "Residual V2": "outputs/worldforge_residual.pth",
}

ACTION_NAMES = {
    value: key for key, value in ACTION_TO_ID.items()
}


# --------------------------------
# Load checkpoint
# --------------------------------

def load_checkpoint(model, path):
    checkpoint = torch.load(
        path,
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

    print(f"Loaded: {path}")
    return model


# --------------------------------
# Create models
# --------------------------------

def load_models():

    models = {}

    models["Improved"] = load_checkpoint(
        ActionConditionedModel(
            num_actions=len(ACTION_TO_ID)
        ),
        MODEL_PATHS["Improved"]
    )

    models["Quality"] = load_checkpoint(
        ActionConditionedModel(
            num_actions=len(ACTION_TO_ID)
        ),
        MODEL_PATHS["Quality"]
    )

    models["Residual V2"] = load_checkpoint(
        ResidualActionConditionedModel(
            num_actions=len(ACTION_TO_ID)
        ),
        MODEL_PATHS["Residual V2"]
    )

    return models


# --------------------------------
# Prepare validation dataset
# --------------------------------

def get_episode_id(value):
    if torch.is_tensor(value):
        return int(value.item())
    return int(value)


def get_validation_indices(dataset):

    random.seed(SEED)

    episode_ids = list(dataset.episode_ids)
    random.shuffle(episode_ids)

    split_index = int(0.8 * len(episode_ids))

    validation_episodes = set(
        episode_ids[split_index:]
    )

    validation_indices = []

    for index in range(len(dataset)):
        sample = dataset[index]
        episode_id = get_episode_id(sample[4])

        if episode_id in validation_episodes:
            validation_indices.append(index)

    return validation_indices


# --------------------------------
# Evaluate models
# --------------------------------

def evaluate(models, dataset, validation_indices):

    results = defaultdict(
        lambda: defaultdict(list)
    )

    print("\nStarting model evaluation...\n")

    with torch.no_grad():

        for count, index in enumerate(validation_indices):

            current, action, amount, target, episode = dataset[index]

            current = current.unsqueeze(0).to(DEVICE)
            action = action.reshape(1).to(DEVICE)
            amount = amount.reshape(1).to(DEVICE)
            target = target.unsqueeze(0).to(DEVICE)

            action_id = int(action.item())
            action_name = ACTION_NAMES[action_id]

            for model_name, model in models.items():

                prediction = model(
                    current,
                    action,
                    amount
                )

                mae = torch.mean(
                    torch.abs(prediction - target)
                ).item()

                mse = torch.mean(
                    (prediction - target) ** 2
                ).item()

                results[model_name][action_name].append(
                    (mae, mse)
                )

            if (count + 1) % 30 == 0:
                print(
                    f"Evaluated {count + 1}/"
                    f"{len(validation_indices)} samples"
                )

    return results


# --------------------------------
# Calculate averages
# --------------------------------

def calculate_average(values):

    mae = np.mean([item[0] for item in values])
    mse = np.mean([item[1] for item in values])

    return float(mae), float(mse)


# --------------------------------
# Print and save results
# --------------------------------

def save_results(results):

    csv_path = os.path.join(
        OUTPUT_DIR,
        "all_models_metrics.csv"
    )

    rows = []

    print("\n" + "=" * 75)
    print("WORLD FORGE - THREE MODEL COMPARISON")
    print("=" * 75)

    for model_name, action_results in results.items():

        all_values = []

        print(f"\nMODEL: {model_name}")
        print("-" * 60)

        print(
            f"{'Action':<18}"
            f"{'MAE':<18}"
            f"{'MSE':<18}"
        )

        for action_name, values in action_results.items():

            mae, mse = calculate_average(values)
            all_values.extend(values)

            print(
                f"{action_name:<18}"
                f"{mae:<18.8f}"
                f"{mse:<18.8f}"
            )

            rows.append([
                model_name,
                action_name,
                len(values),
                mae,
                mse
            ])

        overall_mae, overall_mse = calculate_average(
            all_values
        )

        print("-" * 60)
        print(f"Overall MAE: {overall_mae:.8f}")
        print(f"Overall MSE: {overall_mse:.8f}")

        rows.append([
            model_name,
            "OVERALL",
            len(all_values),
            overall_mae,
            overall_mse
        ])

    with open(csv_path, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "Model",
            "Action",
            "Samples",
            "MAE",
            "MSE"
        ])

        writer.writerows(rows)

    print("\nComparison completed!")
    print(f"Results saved to: {csv_path}")


# --------------------------------
# Main
# --------------------------------

def main():

    print("=" * 60)
    print("WORLD FORGE MODEL COMPARISON")
    print("=" * 60)

    print(f"Device: {DEVICE}")

    dataset = WorldForgeDataset()

    print(f"Dataset loaded: {len(dataset)} pairs")

    validation_indices = get_validation_indices(dataset)

    print(
        f"Validation samples: {len(validation_indices)}"
    )

    models = load_models()

    results = evaluate(
        models,
        dataset,
        validation_indices
    )

    save_results(results)


if __name__ == "__main__":
    main()
