"""Graphics acceleration bootstrap for the headless MetaDrive renderer.

RGB observations are produced by Panda3D/OpenGL even when ``use_render`` is
false.  On WSL, Mesa's default OpenGL driver is ``llvmpipe`` (software), which
makes rendering the dominant cost of PPO training.  When WSL's D3D12 device is
available, this module selects Mesa's hardware D3D12 driver before Panda3D
opens its offscreen buffer.

The module is imported by :mod:`environments.metadrive_env`, so normal
DriveMind entry points (training, evaluation, benchmarks) get the same
configuration.  Explicit user settings always win; see
``docs/archive/environment_notes.md`` for the supported environment variables.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Mapping, MutableMapping, Optional

#: WSL exposes its GPU through this device.  Native Linux hosts do not have it.
_DEFAULT_DXG_PATH = Path("/dev/dxg")

#: MetaDrive hard-codes 8x MSAA.  At 84x84 that costs performance without a
#: meaningful benefit for the policy, so DriveMind defaults to no MSAA.
_DEFAULT_MSAA_SAMPLES = 0


def _env_value(environ: Mapping[str, str], key: str) -> Optional[str]:
    value = environ.get(key)
    return value if value else None


def configure_graphics_environment(
    environ: Optional[MutableMapping[str, str]] = None,
    *,
    dxg_path: Path = _DEFAULT_DXG_PATH,
    nvidia_smi: Optional[str] = None,
) -> Optional[str]:
    """Select Mesa's hardware D3D12 driver on WSL when possible.

    Returns the selected Gallium driver, or ``None`` when the software renderer
    is left in place.  ``GALLIUM_DRIVER`` set by the caller is always respected.
    Set ``DRIVEMIND_WSL_GPU=0`` to disable automatic selection.
    """
    env = os.environ if environ is None else environ

    disabled = _env_value(env, "DRIVEMIND_WSL_GPU")
    if disabled is not None and disabled.lower() in {"0", "false", "no", "off"}:
        return _env_value(env, "GALLIUM_DRIVER")

    if not dxg_path.exists():
        return _env_value(env, "GALLIUM_DRIVER")

    selected = _env_value(env, "GALLIUM_DRIVER")
    if selected is not None and selected != "d3d12":
        # The caller explicitly chose another driver (for example llvmpipe).
        return selected

    env["GALLIUM_DRIVER"] = "d3d12"

    if _env_value(env, "MESA_D3D12_DEFAULT_ADAPTER_NAME") is None:
        adapter = _env_value(env, "DRIVEMIND_D3D12_ADAPTER")
        if adapter is None:
            detected_smi = (
                shutil.which("nvidia-smi")
                if nvidia_smi is None
                else nvidia_smi
            )
            if detected_smi:
                # On hybrid WSL systems Mesa otherwise picks the integrated GPU.
                adapter = "NVIDIA"
        if adapter:
            env["MESA_D3D12_DEFAULT_ADAPTER_NAME"] = adapter

    return "d3d12"


def panda3d_msaa_samples(
    environ: Optional[Mapping[str, str]] = None,
) -> int:
    """Return the configured MSAA sample count (default: 0)."""
    env = os.environ if environ is None else environ
    raw = _env_value(env, "DRIVEMIND_MSAA")
    if raw is None:
        return _DEFAULT_MSAA_SAMPLES
    try:
        samples = int(raw)
    except ValueError:
        return _DEFAULT_MSAA_SAMPLES
    return max(0, samples)


def configure_panda3d_graphics(
    environ: Optional[Mapping[str, str]] = None,
) -> int:
    """Apply the MSAA override after MetaDrive has loaded its own PRC values.

    MetaDrive's ``engine_core`` module calls ``loadPrcFileData`` at import time,
    so this must run after that import.  Later PRC values take precedence.
    """
    from panda3d.core import loadPrcFileData

    samples = panda3d_msaa_samples(environ)
    loadPrcFileData(
        "", f"framebuffer-multisample {1 if samples > 0 else 0}"
    )
    loadPrcFileData("", f"multisamples {samples}")
    return samples
