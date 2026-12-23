
import torch
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "outputs"

files = [
    OUTPUT_DIR / "worldforge_previous.pth",
    OUTPUT_DIR / "worldforge_improved.pth"
]

all_states = []

for file_path in files:

    print("\n" + "=" * 50)
    print("CHECKPOINT:", file_path.name)
    print("=" * 50)

    checkpoint = torch.load(
        file_path,
        map_location="cpu",
        weights_only=True
    )

    state = checkpoint["model_state_dict"]
    all_states.append(state)

    print("Saved epoch:", checkpoint.get("epochs"))
    print("Validation loss:", checkpoint.get("validation_loss"))

    print("\nMODEL LAYERS:")

    for name, tensor in state.items():
        print(f"{name}: {tuple(tensor.shape)}")

# Compare architectures
previous = all_states[0]
improved = all_states[1]

same_keys = previous.keys() == improved.keys()

same_shapes = (
    same_keys
    and all(
        previous[key].shape == improved[key].shape
        for key in previous
    )
)

print("\n" + "=" * 50)
print("ARCHITECTURE COMPARISON")
print("=" * 50)

print("Same layer names:", same_keys)
print("Same tensor shapes:", same_shapes)

if same_shapes:
    print("Both checkpoints have compatible architectures.")
else:
    print("The checkpoints have different architectures.")
