import csv
from collections import defaultdict
from pathlib import Path

import torch

from latent_sequence_dataset import LatentSequenceDataset

ROOT = Path(__file__).resolve().parent.parent

with open(
    ROOT / "data/actions.csv",
    newline="",
    encoding="utf-8-sig",
) as f:
    rows = list(csv.DictReader(f))

data = torch.load(
    ROOT / "outputs/latents/worldforge_latents.pt",
    map_location="cpu",
    weights_only=True,
)

checkpoint = torch.load(
    ROOT / "outputs/worldforge_latent_transformer.pth",
    map_location="cpu",
    weights_only=True,
)

val_episodes = set(checkpoint["validation_episodes"])
turns = {"TURN_LEFT", "TURN_RIGHT"}

raw_groups = defaultdict(set)
for row in rows:
    if int(row["episode_id"]) in val_episodes:
        if row["action"] in turns:
            key = (row["episode_id"], row["current_frame"])
            raw_groups[key].add(row["action"])

dataset = LatentSequenceDataset(sequence_length=3)
sequence_groups = defaultdict(set)

for chain in dataset.samples:
    row = rows[chain[-1]]
    if int(row["episode_id"]) not in val_episodes:
        continue
    if row["action"] in turns:
        key = tuple(chain[:-1])
        sequence_groups[key].add(row["action"])

print(
    "Validation turn pairs in CSV:",
    sum(turns <= actions for actions in raw_groups.values()),
)
print(
    "Validation turn pairs with 3-frame history:",
    sum(turns <= actions for actions in sequence_groups.values()),
)

print("\nExample validation turn rows:")
shown = 0
for row in rows:
    if int(row["episode_id"]) in val_episodes:
        if row["action"] in turns:
            print(
                row["episode_id"],
                row["current_frame"],
                row["action"],
                row["next_frame"],
            )
            shown += 1
            if shown == 8:
                break
print("\nChecking branch inputs against sequence frames:")
for i, row in enumerate(rows):
    if (
        int(row["episode_id"]) in val_episodes
        and row["action"] == "TURN_LEFT"
        and "turn_input" in row["current_frame"]
    ):
        matches = [
            j for j, other in enumerate(rows)
            if other["episode_id"] == row["episode_id"]
            and "_frame_" in other["current_frame"]
            and torch.allclose(
                data["current_latents"][i],
                data["current_latents"][j],
                atol=1e-5,
                rtol=1e-4,
            )
        ]
        print(
            "Episode:", row["episode_id"],
            "Matching sequence inputs:",
            [rows[j]["current_frame"] for j in matches],
        )
        break
print("\nChecking for two predecessors of paired turn inputs:")
by_next = defaultdict(list)
turn_inputs = defaultdict(dict)

for i, row in enumerate(rows):
    ep = int(row["episode_id"])
    if ep not in val_episodes:
        continue
    by_next[(ep, row["next_frame"])].append(i)
    if row["action"] in turns:
        turn_inputs[(ep, row["current_frame"])][row["action"]] = i

paired = 0
with_history = 0

for (ep, frame), actions in turn_inputs.items():
    if not turns <= actions.keys():
        continue
    paired += 1
    left = actions["TURN_LEFT"]
    right = actions["TURN_RIGHT"]

    if not torch.allclose(
        data["current_latents"][left],
        data["current_latents"][right],
        atol=1e-5, rtol=1e-4,
    ):
        continue

    for j in by_next.get((ep, frame), []):
        if not torch.allclose(
            data["next_latents"][j],
            data["current_latents"][left],
            atol=1e-5, rtol=1e-4,
        ):
            continue
        prev_frame = rows[j]["current_frame"]
        for k in by_next.get((ep, prev_frame), []):
            if k == j or k in (left, right):
                continue
            if torch.allclose(
                data["next_latents"][k],
                data["current_latents"][j],
                atol=1e-5, rtol=1e-4,
            ):
                with_history += 1
                break
        else:
            continue
        break

print("Paired turn inputs:", paired)
print("Paired inputs with 3-frame history:", with_history)