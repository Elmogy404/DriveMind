import torch
import torch.nn as nn


class CNNEncoder(nn.Module):

    def __init__(
        self,
        output_dim=512,
        in_channels=9,
        input_height=84,
        input_width=84,
    ):
        super().__init__()

        if min(in_channels, input_height, input_width) < 1:
            raise ValueError(
                "in_channels, input_height and input_width must be >= 1, "
                f"got {in_channels}, {input_height}, {input_width}."
            )

        self.in_channels = in_channels
        self.input_height = input_height
        self.input_width = input_width

        self.cnn = nn.Sequential(

            # Input: (Batch, in_channels, input_height, input_width)
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=32,
                kernel_size=8,
                stride=4
            ),
            nn.ReLU(),

            # (Batch, 32, 20, 20) for the default 84 x 84 input
            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=4,
                stride=2
            ),
            nn.ReLU(),

            # (Batch, 64, 9, 9) for the default 84 x 84 input
            nn.Conv2d(
                in_channels=64,
                out_channels=64,
                kernel_size=3,
                stride=1
            ),
            nn.ReLU(),

            nn.Flatten()
        )

        # Derive the flattened size from the configured input instead of
        # hard-coding 64 * 7 * 7, so changing the resolution later only
        # requires unlocking the feature extractor.
        with torch.no_grad():
            dummy = torch.zeros(
                1,
                in_channels,
                input_height,
                input_width
            )
            flattened_dim = int(self.cnn(dummy).shape[1])

        self.flattened_dim = flattened_dim

        self.projection = nn.Sequential(
            nn.Linear(flattened_dim, output_dim),
            nn.ReLU()
        )

        self.output_dim = output_dim

    def forward(self, image):
        features = self.cnn(image)
        features = self.projection(features)

        return features
