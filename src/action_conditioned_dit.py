import torch
import torch.nn as nn


class ActionConditionedDiT(nn.Module):
    def __init__(
        self,
        num_actions=5,
        sequence_length=3,
        latent_size=32,
        latent_channels=4,
        patch_size=4,
        hidden_dim=128,
        depth=4,
        num_heads=4,
    ):
        super().__init__()

        if latent_size % patch_size != 0:
            raise ValueError("latent_size must be divisible by patch_size")

        self.sequence_length = sequence_length
        self.latent_size = latent_size
        self.latent_channels = latent_channels
        self.patch_size = patch_size
        self.grid_size = latent_size // patch_size
        self.num_patches = self.grid_size ** 2

        # Embed spatial patches from all history frames.
        self.patch_embed = nn.Conv2d(
            sequence_length * latent_channels,
            hidden_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

        self.position_embed = nn.Parameter(
            torch.zeros(1, self.num_patches, hidden_dim)
        )
        nn.init.trunc_normal_(self.position_embed, std=0.02)

        self.action_embed = nn.Embedding(num_actions, hidden_dim)

        self.amount_embed = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        block = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.transformer = nn.TransformerEncoder(
            block,
            num_layers=depth,
            enable_nested_tensor=False,
        )

        self.output = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(
                hidden_dim,
                latent_channels * patch_size ** 2,
            ),
        )

    def forward(self, history, action, amount):
        # history: [B, T, C, H, W]
        b, t, c, h, w = history.shape

        if (t, c, h, w) != (
            self.sequence_length,
            self.latent_channels,
            self.latent_size,
            self.latent_size,
        ):
            raise ValueError("Unexpected history shape")

        x = history.reshape(b, t * c, h, w)
        x = self.patch_embed(x)
        x = x.flatten(2).transpose(1, 2)

        condition = (
            self.action_embed(action.long().reshape(b))
            + self.amount_embed(
                amount.to(dtype=x.dtype).reshape(b, 1)
            )
        )

        x = x + self.position_embed + condition.unsqueeze(1)
        x = self.transformer(x)
        x = self.output(x)

        # Reassemble patches into a latent frame.
        g = self.grid_size
        p = self.patch_size

        x = x.reshape(b, g, g, c, p, p)
        x = x.permute(0, 3, 1, 4, 2, 5)
        return x.reshape(b, c, h, w)


if __name__ == "__main__":
    model = ActionConditionedDiT()
    model.eval()

    history = torch.randn(2, 3, 4, 32, 32)
    action = torch.tensor([1, 2])
    amount = torch.tensor([0.0, 0.0])

    with torch.no_grad():
        prediction = model(history, action, amount)

    print("History shape:", history.shape)
    print("Prediction shape:", prediction.shape)
    print("Parameters:", sum(p.numel() for p in model.parameters()))

    assert prediction.shape == (2, 4, 32, 32)
    print("Transformer model test passed!")