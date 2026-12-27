import csv
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import Dataset


ROOT = Path(__file__).resolve().parent.parent


class LatentSequenceDataset(Dataset):
    def __init__(self, sequence_length=3):
        if sequence_length < 1:
            raise ValueError("sequence_length must be positive")

        self.sequence_length = sequence_length

        data = torch.load(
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

        self.current = data["current_latents"]
        self.next = data["next_latents"]
        self.actions = data["actions"]
        self.amounts = data["amounts"]
        self.action_to_id = data["action_to_id"]

        if len(rows) != len(self.current):
            raise ValueError("CSV and latent row counts differ")

        # Index transitions by episode and input frame.
        lookup = defaultdict(list)
        for i, row in enumerate(rows):
            key = (row["episode_id"], row["current_frame"])
            lookup[key].append(i)

        self.samples = []

        def extend(chain):
            if len(chain) == self.sequence_length:
                self.samples.append(tuple(chain))
                return

            last = chain[-1]
            row = rows[last]
            key = (row["episode_id"], row["next_frame"])

            for j in lookup.get(key, []):
                if j in chain:
                    continue
                if not torch.allclose(
                    self.next[last], self.current[j],
                    atol=1e-5, rtol=1e-4,
                ):
                    continue
                extend(chain + [j])

        for i in range(len(rows)):
            extend([i])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        chain = self.samples[index]
        last = chain[-1]

        return {
            "history": self.current[list(chain)],
            "action": self.actions[last],
            "amount": self.amounts[last],
            "target": self.next[last],
        }


if __name__ == "__main__":
    dataset = LatentSequenceDataset(sequence_length=3)
    print("Sequence samples:", len(dataset))

    if len(dataset):
        sample = dataset[0]
        print("History shape:", sample["history"].shape)
        print("Target shape:", sample["target"].shape)
        print("Action:", sample["action"].item())
        print("Amount:", sample["amount"].item())