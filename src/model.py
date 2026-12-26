
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------
# RESIDUAL BLOCK
# --------------------------------------------------

class ResidualBlock(nn.Module):

    def __init__(self, channels):

        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(channels)
        )

        self.activation = nn.ReLU(inplace=True)

    def forward(self, x):

        residual = x

        output = self.block(x)

        output = output + residual

        return self.activation(output)


# --------------------------------------------------
# ORIGINAL MODEL
# --------------------------------------------------

class ActionConditionedModel(nn.Module):

    def __init__(self, num_actions=5):

        super().__init__()

        self.image_encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU()
        )

        self.action_embedding = nn.Embedding(
            num_actions, 16
        )

        self.amount_encoder = nn.Sequential(
            nn.Linear(1, 16),
            nn.ReLU(),
            nn.Linear(16, 16),
            nn.ReLU()
        )

        self.feature_fusion = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU()
        )

        self.decoder = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 3, 3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, frame, action, amount):

        image_features = self.image_encoder(frame)

        action_features = self.action_embedding(action)

        amount = amount.view(-1, 1)
        amount_features = self.amount_encoder(amount)

        action_features = action_features[:, :, None, None]
        amount_features = amount_features[:, :, None, None]

        action_features = action_features.expand(
            -1, -1, 64, 64
        )

        amount_features = amount_features.expand(
            -1, -1, 64, 64
        )

        combined = torch.cat(
            [
                image_features,
                action_features,
                amount_features
            ],
            dim=1
        )

        fused = self.feature_fusion(combined)

        return self.decoder(fused)


# --------------------------------------------------
# NEW RESIDUAL ACTION-CONDITIONED MODEL V2
# --------------------------------------------------

class ResidualActionConditionedModel(nn.Module):

    def __init__(self, num_actions=5):

        super().__init__()

        # Image encoder
        self.encoder1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            ResidualBlock(32)
        )

        self.down1 = nn.Conv2d(
            32, 64, kernel_size=3,
            stride=2, padding=1
        )

        self.encoder2 = nn.Sequential(
            nn.ReLU(inplace=True),
            ResidualBlock(64)
        )

        self.down2 = nn.Conv2d(
            64, 128, kernel_size=3,
            stride=2, padding=1
        )

        # Action encoding
        self.action_embedding = nn.Embedding(
            num_actions, 16
        )

        self.amount_encoder = nn.Sequential(
            nn.Linear(1, 16),
            nn.ReLU(),
            nn.Linear(16, 16),
            nn.ReLU()
        )

        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Conv2d(
                160, 128, 3, padding=1
            ),
            nn.ReLU(inplace=True),
            ResidualBlock(128),
            ResidualBlock(128)
        )

        # Decoder with skip connections
        self.up1 = nn.ConvTranspose2d(
            128, 64, kernel_size=2, stride=2
        )

        self.decoder1 = nn.Sequential(
            nn.Conv2d(
                128, 64, 3, padding=1
            ),
            nn.ReLU(inplace=True),
            ResidualBlock(64)
        )

        self.up2 = nn.ConvTranspose2d(
            64, 32, kernel_size=2, stride=2
        )

        self.decoder2 = nn.Sequential(
            nn.Conv2d(
                64, 32, 3, padding=1
            ),
            nn.ReLU(inplace=True),
            ResidualBlock(32),
            ResidualBlock(32)
        )

        # Final image reconstruction
        self.output_layer = nn.Sequential(
            nn.Conv2d(
                32, 16, 3, padding=1
            ),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                16, 3, 3, padding=1
            ),
            nn.Sigmoid()
        )

    def forward(self, frame, action, amount):

        # Encoder
        skip1 = self.encoder1(frame)

        encoded2 = self.down1(skip1)
        skip2 = self.encoder2(encoded2)

        encoded3 = self.down2(skip2)

        # Action features
        action_features = self.action_embedding(action)

        amount = amount.view(-1, 1)

        amount_features = self.amount_encoder(amount)

        condition = torch.cat(
            [
                action_features,
                amount_features
            ],
            dim=1
        )

        condition = condition[:, :, None, None]

        condition = condition.expand(
            -1, -1,
            encoded3.shape[2],
            encoded3.shape[3]
        )

        # Bottleneck
        combined = torch.cat(
            [encoded3, condition],
            dim=1
        )

        bottleneck = self.bottleneck(combined)

        # Decoder + first skip connection
        up1 = self.up1(bottleneck)

        if up1.shape[2:] != skip2.shape[2:]:
            up1 = F.interpolate(
                up1,
                size=skip2.shape[2:],
                mode="bilinear",
                align_corners=False
            )

        decoded1 = torch.cat(
            [up1, skip2],
            dim=1
        )

        decoded1 = self.decoder1(decoded1)

        # Decoder + second skip connection
        up2 = self.up2(decoded1)

        if up2.shape[2:] != skip1.shape[2:]:
            up2 = F.interpolate(
                up2,
                size=skip1.shape[2:],
                mode="bilinear",
                align_corners=False
            )

        decoded2 = torch.cat(
            [up2, skip1],
            dim=1
        )

        decoded2 = self.decoder2(decoded2)

        # Predict next frame
        return self.output_layer(decoded2)


# --------------------------------------------------
# MODEL TEST
# --------------------------------------------------

if __name__ == "__main__":

    model = ResidualActionConditionedModel(
        num_actions=5
    )

    sample_frame = torch.rand(
        1, 3, 64, 64
    )

    sample_action = torch.tensor([0])

    sample_amount = torch.tensor([2.0])

    prediction = model(
        sample_frame,
        sample_action,
        sample_amount
    )

    print("\nWorld Forge Residual Model V2")
    print("--------------------------------")

    print("Input:", sample_frame.shape)
    print("Action:", sample_action.item())
    print("Amount:", sample_amount.item())
    print("Output:", prediction.shape)

    print(
        "Parameters:",
        sum(p.numel() for p in model.parameters())
    )

    assert prediction.shape == sample_frame.shape

    print("\nResidual model test successful!")
