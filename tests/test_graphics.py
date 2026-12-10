"""Tests for the WSL graphics bootstrap and MSAA override."""

from __future__ import annotations

from pathlib import Path

from environments.graphics import (
    configure_graphics_environment,
    panda3d_msaa_samples,
)


def _wsl_device(tmp_path: Path) -> Path:
    device = tmp_path / "dxg"
    device.touch()
    return device


def test_selects_d3d12_and_nvidia_adapter(tmp_path):
    env = {}
    selected = configure_graphics_environment(
        env,
        dxg_path=_wsl_device(tmp_path),
        nvidia_smi="/usr/lib/wsl/lib/nvidia-smi",
    )
    assert selected == "d3d12"
    assert env["GALLIUM_DRIVER"] == "d3d12"
    assert env["MESA_D3D12_DEFAULT_ADAPTER_NAME"] == "NVIDIA"


def test_uses_mesa_default_adapter_without_nvidia(tmp_path):
    env = {}
    configure_graphics_environment(
        env,
        dxg_path=_wsl_device(tmp_path),
        nvidia_smi="",
    )
    assert env["GALLIUM_DRIVER"] == "d3d12"
    assert "MESA_D3D12_DEFAULT_ADAPTER_NAME" not in env


def test_explicit_adapter_is_preserved(tmp_path):
    env = {"MESA_D3D12_DEFAULT_ADAPTER_NAME": "Intel"}
    configure_graphics_environment(
        env,
        dxg_path=_wsl_device(tmp_path),
        nvidia_smi="/usr/lib/wsl/lib/nvidia-smi",
    )
    assert env["MESA_D3D12_DEFAULT_ADAPTER_NAME"] == "Intel"


def test_explicit_driver_is_preserved(tmp_path):
    env = {"GALLIUM_DRIVER": "llvmpipe"}
    selected = configure_graphics_environment(
        env,
        dxg_path=_wsl_device(tmp_path),
        nvidia_smi="/usr/lib/wsl/lib/nvidia-smi",
    )
    assert selected == "llvmpipe"
    assert env == {"GALLIUM_DRIVER": "llvmpipe"}


def test_non_wsl_host_is_untouched(tmp_path):
    env = {}
    selected = configure_graphics_environment(
        env,
        dxg_path=tmp_path / "missing",
        nvidia_smi="/usr/bin/nvidia-smi",
    )
    assert selected is None
    assert env == {}


def test_disable_flag_skips_auto_selection(tmp_path):
    env = {"DRIVEMIND_WSL_GPU": "0"}
    selected = configure_graphics_environment(
        env,
        dxg_path=_wsl_device(tmp_path),
        nvidia_smi="/usr/lib/wsl/lib/nvidia-smi",
    )
    assert selected is None
    assert env == {"DRIVEMIND_WSL_GPU": "0"}


def test_msaa_defaults_to_disabled():
    assert panda3d_msaa_samples({}) == 0


def test_msaa_can_be_restored():
    assert panda3d_msaa_samples({"DRIVEMIND_MSAA": "8"}) == 8


def test_invalid_msaa_falls_back_to_disabled():
    assert panda3d_msaa_samples({"DRIVEMIND_MSAA": "lots"}) == 0
    assert panda3d_msaa_samples({"DRIVEMIND_MSAA": "-4"}) == 0
