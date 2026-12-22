[Back to README](../README.md)

# Windows setup

The team can set up the full DriveMind environment on Windows 10/11 with one
command. No admin rights and no preinstalled Python are required.

## Quick start

Double-click:

```text
setup_windows.bat
```

Or run from PowerShell:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup_windows.ps1
```

The first run downloads uv, Python 3.10, PyTorch, the pinned Python packages,
MetaDrive 0.4.3 at the project's pinned commit, and MetaDrive's asset bundle
(about 170 MB). A CUDA PyTorch build is selected automatically when
`nvidia-smi` is available.

When it finishes:

```powershell
.\.venv\Scripts\Activate.ps1
python run_simulation.py
```

## Options

```powershell
# Force CPU PyTorch (smaller download; use if there is no NVIDIA GPU)
.\setup_windows.bat -TorchBackend cpu

# Force a CUDA build instead of auto-detecting
.\setup_windows.bat -TorchBackend cu126
.\setup_windows.bat -TorchBackend cu130

# Skip the 170 MB MetaDrive asset download
.\setup_windows.bat -SkipAssets

# Re-download MetaDrive assets
.\setup_windows.bat -UpdateAssets

# Rebuild an existing / copied Linux virtual environment
.\setup_windows.bat -Recreate

# Skip the final pytest smoke test
.\setup_windows.bat -SkipTests
```

If assets were skipped, download them later with:

```powershell
.\.venv\Scripts\python.exe -m metadrive.pull_asset
```

## What the script does

1. Downloads `uv` if needed and uses it to install Python 3.10.
2. Creates `.venv`.
3. Installs PyTorch 2.14.1 (CPU or CUDA) plus `requirements.txt`.
4. Downloads MetaDrive source at commit `fe54b033` and applies the project's
   uint8 image-observation patch.
5. Installs MetaDrive and DriveMind in editable mode.
6. Downloads MetaDrive assets unless `-SkipAssets` is used.
7. Verifies imports and runs `tests/test_config_validation.py`.

## Troubleshooting

- **The CUDA build installs but `torch.cuda.is_available()` is false:** update
  the NVIDIA driver, or rerun with `-TorchBackend cpu`.
- **An old `.venv` from Linux is present:** run `setup_windows.bat -Recreate`.
- **The `metadrive` folder is incomplete:** delete it and rerun the setup.
- **Corporate proxy/network blocks downloads:** configure PowerShell proxy or
  rerun after the network allows GitHub, PyPI, and PyTorch download hosts.

The Windows setup is separate from the Linux/WSL instructions in `README.md`.
