
from pathlib import Path

import torch
import numpy as np
from PIL import Image, ImageDraw

from dataset import WorldForgeDataset
from model import ActionConditionedModel


ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "outputs" / "worldforge_improved.pth"
OUTPUT_PATH = ROOT / "outputs" / "improved_prediction.png"

ACTION_NAMES = {
    0: "MOVE_FORWARD",
    1: "TURN_LEFT",
    2: "TURN_RIGHT",
    3: "PICK_OBJECT",
    4: "DROP_OBJECT",
}


def tensor_to_image(tensor):

    array = tensor.detach().cpu().clamp(0, 1).numpy()

    array = (
        array.transpose(1, 2, 0) * 255
    ).astype(np.uint8)

    return Image.fromarray(array)


def test_model():

    device = torch.device("cpu")

    dataset = WorldForgeDataset()

    # Use an episode reserved for validation
    validation_episode = 80

    sample_index = next(
        i for i, sample in enumerate(dataset.samples)
        if int(sample["episode_id"]) == validation_episode
    )

    current, action, amount, target, episode = dataset[
        sample_index
    ]

    current_batch = current.unsqueeze(0)
    action_batch = action.unsqueeze(0)
    amount_batch = amount.unsqueeze(0)

    model = ActionConditionedModel(num_actions=5)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    with torch.no_grad():

        prediction = model(
            current_batch,
            action_batch,
            amount_batch
        )

    current_image = tensor_to_image(current)
    predicted_image = tensor_to_image(prediction[0])
    actual_image = tensor_to_image(target)

    comparison = Image.new(
        "RGB",
        (64 * 3, 100),
        "white"
    )

    comparison.paste(current_image, (0, 30))
    comparison.paste(predicted_image, (64, 30))
    comparison.paste(actual_image, (128, 30))

    draw = ImageDraw.Draw(comparison)

    draw.text((3, 8), "Current")
    draw.text((67, 8), "Predicted")
    draw.text((131, 8), "Actual")

    comparison = comparison.resize((384, 600))

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    comparison.save(OUTPUT_PATH)

    print("\nImproved prediction test completed!")

    print("Episode:", episode.item())
    print("Action:", ACTION_NAMES[action.item()])
    print("Amount:", amount.item())

    print("Prediction saved:", OUTPUT_PATH)


if __name__ == "__main__":
    test_model()
