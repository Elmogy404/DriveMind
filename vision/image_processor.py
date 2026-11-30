import numpy as np
import torch


def preprocess_image(image: np.ndarray) -> torch.Tensor:
    """
    Convert MetaDrive RGB image observation into a PyTorch tensor.

    Input:
        image: (84, 84, 3, 3)
               (Height, Width, RGB Channels, Frame Stack)

    Output:
        tensor: (9, 84, 84)
                (Stacked RGB Channels, Height, Width)
    """

    # 1. Validate input type
    if not isinstance(image, np.ndarray):
        raise TypeError("Image must be a NumPy array.")

    # 2. Validate shape
    if image.shape != (84, 84, 3, 3):
        raise ValueError(f"Expected image shape (84, 84, 3, 3), got {image.shape}")

    # 3. Validate data type
    if image.dtype != np.float32:
        raise TypeError(f"Expected float32, got {image.dtype}")

    # 4. Validate numerical values
    if not np.isfinite(image).all():
        raise ValueError("Image contains NaN or infinite values.")

    if image.min() < 0.0 or image.max() > 1.0:
        raise ValueError("Image values must be between 0 and 1.")

    # 5. Rearrange dimensions:
    # (H, W, C, Stack) -> (Stack, C, H, W)
    image = np.transpose(image, (3, 2, 0, 1))

    # 6. Combine frame and RGB dimensions:
    # (Stack, C, H, W) -> (Stack*C, H, W)
    image = image.reshape(9, 84, 84)

    # 7. Convert to PyTorch tensor
    tensor = torch.from_numpy(np.ascontiguousarray(image))

    return tensor
