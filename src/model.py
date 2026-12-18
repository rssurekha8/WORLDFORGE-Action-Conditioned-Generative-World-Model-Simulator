
import torch
import torch.nn as nn


class ActionConditionedModel(nn.Module):

    def __init__(self, num_actions=5):

        super().__init__()

        # Extract image features without reducing resolution
        self.image_encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU()
        )

        # Encode action type
        self.action_embedding = nn.Embedding(
            num_actions, 16
        )

        # Encode action amount
        self.amount_encoder = nn.Sequential(
            nn.Linear(1, 16),
            nn.ReLU(),
            nn.Linear(16, 16),
            nn.ReLU()
        )

        # Combine image, action and amount features
        self.feature_fusion = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU()
        )

        # Generate predicted next frame
        self.decoder = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv2d(16, 3, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, frame, action, amount):

        # Image features: [batch, 32, 64, 64]
        image_features = self.image_encoder(frame)

        # Action features: [batch, 16]
        action_features = self.action_embedding(action)

        # Amount features: [batch, 16]
        amount = amount.view(-1, 1)
        amount_features = self.amount_encoder(amount)

        # Expand action information across image dimensions
        action_features = action_features[:, :, None, None]
        amount_features = amount_features[:, :, None, None]

        action_features = action_features.expand(
            -1, -1, 64, 64
        )

        amount_features = amount_features.expand(
            -1, -1, 64, 64
        )

        # Combine all features
        combined = torch.cat(
            [
                image_features,
                action_features,
                amount_features
            ],
            dim=1
        )

        # Fuse action-conditioned features
        fused_features = self.feature_fusion(combined)

        # Predict next frame
        predicted_frame = self.decoder(fused_features)

        return predicted_frame


if __name__ == "__main__":

    model = ActionConditionedModel()

    sample_frame = torch.rand(1, 3, 64, 64)
    sample_action = torch.tensor([0])
    sample_amount = torch.tensor([2.0])

    prediction = model(
        sample_frame,
        sample_action,
        sample_amount
    )

    print("WorldForge high-resolution model test successful!")
    print("Input image:", sample_frame.shape)
    print("Action:", sample_action.item())
    print("Amount:", sample_amount.item())
    print("Predicted image:", prediction.shape)
