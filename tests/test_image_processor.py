import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from vision.image_processor import preprocess_image


image = np.random.rand(84, 84, 3, 3).astype(np.float32)

tensor = preprocess_image(image)

print("Input shape:", image.shape)
print("Output shape:", tensor.shape)
print("Output dtype:", tensor.dtype)

assert tensor.shape == (9, 84, 84)
assert tensor.dtype == torch.float32

print("Image processor test passed!")
