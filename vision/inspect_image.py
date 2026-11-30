import sys
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from environments.metadrive_env import DriveMindEnv

env = DriveMindEnv()

try:
    obs, info = env.reset(seed=42)

    image = obs["image"]
    telemetry = obs["telemetry"]

    print("Image information:")
    print("Shape:", image.shape)
    print("Data type:", image.dtype)
    print("Minimum:", image.min())
    print("Maximum:", image.max())

    print("\nTelemetry information:")
    print("Shape:", telemetry.shape)
    print("Values:", telemetry)

    assert image.shape == (84, 84, 3, 3)
    assert image.dtype == np.float32
    assert np.isfinite(image).all()

    print("\nImage inspection passed!")

finally:
    env.close()
