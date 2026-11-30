import torch
import torch.nn as nn


class CNNEncoder(nn.Module):

    def __init__(self, output_dim=512):
        super().__init__()

        self.cnn = nn.Sequential(

            # Input: (Batch, 9, 84, 84)
            nn.Conv2d(
                in_channels=9,
                out_channels=32,
                kernel_size=8,
                stride=4
            ),
            nn.ReLU(),

            # (Batch, 32, 20, 20)
            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=4,
                stride=2
            ),
            nn.ReLU(),

            # (Batch, 64, 9, 9)
            nn.Conv2d(
                in_channels=64,
                out_channels=64,
                kernel_size=3,
                stride=1
            ),
            nn.ReLU(),

            nn.Flatten()
        )

        self.projection = nn.Sequential(
            nn.Linear(64 * 7 * 7, output_dim),
            nn.ReLU()
        )

        self.output_dim = output_dim

    def forward(self, image):
        features = self.cnn(image)
        features = self.projection(features)

        return features
