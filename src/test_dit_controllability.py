from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

from action_conditioned_dit import ActionConditionedDiT
from latent_sequence_dataset import LatentSequenceDataset

ROOT = Path(__file__).resolve().parent.parent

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

dataset = LatentSequenceDataset(sequence_length=3)
model = ActionConditionedDiT(**checkpoint["model_config"])
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

mapping = checkpoint["action_to_id"]
left = mapping["TURN_LEFT"]
right = mapping["TURN_RIGHT"]
val_episodes = set(checkpoint["validation_episodes"])

groups = defaultdict(dict)
for i, chain in enumerate(dataset.samples):
    if int(latents["episode_ids"][chain[-1]]) not in val_episodes:
        continue
    sample = dataset[i]
    action = int(sample["action"])
    if action in (left, right):
        groups[chain[:-1]][action] = i

pairs = [
    (g[left], g[right])
    for g in groups.values()
    if left in g and right in g
]

print("Held-out left/right pairs:", len(pairs))

metrics = []
with torch.no_grad():
    for li, ri in pairs:
        l, r = dataset[li], dataset[ri]
        if not torch.allclose(l["history"], r["history"]):
            continue
        if not torch.allclose(l["amount"], r["amount"]):
            continue

        history = l["history"].unsqueeze(0).repeat(2, 1, 1, 1, 1)
        actions = torch.tensor([left, right])
        amounts = l["amount"].reshape(1).repeat(2)
        pred = model(history, actions, amounts)
        targets = torch.stack([l["target"], r["target"]])

        metrics.append([
            F.mse_loss(pred, targets).item(),
            F.mse_loss(pred, targets.flip(0)).item(),
            F.mse_loss(pred[0], pred[1]).item(),
        ])

print("Matched pairs evaluated:", len(metrics))
if metrics:
    correct, swapped, difference = torch.tensor(metrics).mean(0).tolist()
    print(f"Correct-action MSE: {correct:.6f}")
    print(f"Swapped-action MSE: {swapped:.6f}")
    print(f"Prediction difference MSE: {difference:.6f}")