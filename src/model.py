
import torch
import torch.nn as nn


class ActionConditionedModel(nn.Module):

    def __init__(self, num_actions=5):

        super().__init__()

        # Encode the current warehouse image
        self.image_encoder = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        # Encode action type
        self.action_embedding = nn.Embedding(
            num_actions,
            32
        )

        # Encode action amount
        self.amount_encoder = nn.Sequential(
            nn.Linear(1, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU()
        )

        # Decode combined image and action features
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(
                96, 32, kernel_size=2, stride=2
            ),
            nn.ReLU(),

            nn.ConvTranspose2d(
                32, 16, kernel_size=2, stride=2
            ),
            nn.ReLU(),

            nn.Conv2d(
                16, 3, kernel_size=3, padding=1
            ),
            nn.Sigmoid()
        )

    def forward(self, frame, action, amount):

        # Image features: [batch, 32, 16, 16]
        image_features = self.image_encoder(frame)

        # Action features: [batch, 32]
        action_features = self.action_embedding(action)

        # Amount features: [batch, 32]
        amount = amount.view(-1, 1)
        amount_features = self.amount_encoder(amount)

        # Expand action information across image dimensions
        action_features = action_features[:, :, None, None]
        amount_features = amount_features[:, :, None, None]

        action_features = action_features.expand(
            -1, -1,
            image_features.shape[2],
            image_features.shape[3]
        )

        amount_features = amount_features.expand(
            -1, -1,
            image_features.shape[2],
            image_features.shape[3]
        )

        # Combine image, action and amount
        combined = torch.cat(
            [
                image_features,
                action_features,
                amount_features
            ],
            dim=1
        )

        # Predict next frame
        predicted_frame = self.decoder(combined)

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

    print("WorldForge improved model test successful!")
    print("Input image:", sample_frame.shape)
    print("Action:", sample_action.item())
    print("Amount:", sample_amount.item())
    print("Predicted image:", prediction.shape)
