<#
.SYNOPSIS
    One-shot Windows setup for DriveMind.

.DESCRIPTION
    Creates a Python 3.10 virtual environment, installs PyTorch (CPU or CUDA),
    installs the pinned project and MetaDrive dependencies, downloads the exact
    MetaDrive source/assets used by this project, applies the small MetaDrive
    image-observation patch, and runs a quick import/test check.

    Requirements: Windows 10/11 and internet access. Python does not need to be
    installed already; uv will download it.

.PARAMETER TorchBackend
    auto (default): use CUDA if an NVIDIA GPU is detected, otherwise CPU.
    cpu: force the CPU PyTorch wheel.
    cu126 / cu130: force a CUDA PyTorch wheel.

.PARAMETER SkipAssets
    Do not download the MetaDrive asset bundle (about 170 MB).

.PARAMETER UpdateAssets
    Re-download the MetaDrive asset bundle even if it already exists.

.PARAMETER SkipTests
    Skip the final pytest smoke test.

.PARAMETER Recreate
    Delete and recreate an existing .venv before installing.

.EXAMPLE
    .\setup_windows.bat

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1 -TorchBackend cpu

.EXAMPLE
    .\setup_windows.bat -TorchBackend cu126
#>

[CmdletBinding()]
param(
    [ValidateSet("auto", "cpu", "cu126", "cu130")]
    [string]$TorchBackend = "auto",

    [switch]$SkipAssets,
    [switch]$UpdateAssets,
    [switch]$SkipTests,
    [switch]$Recreate
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$Root = $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($Root)) {
    $Root = (Get-Location).Path
}
Set-Location -LiteralPath $Root

$Venv = Join-Path $Root ".venv"
$Python = Join-Path $Venv "Scripts\python.exe"
$MetaDriveRoot = Join-Path $Root "metadrive"
$MetaDriveCommit = "fe54b03327b14bcfc17a9a04b60c8abbee4d7ab1"
$MetaDriveArchive = "https://github.com/metadriverse/metadrive/archive/$MetaDriveCommit.zip"

function Write-Step {
    param([string]$Message)
    Write-Host ""
    Write-Host "==> $Message" -ForegroundColor Cyan
}

function Write-Note {
    param([string]$Message)
    Write-Host "    $Message" -ForegroundColor DarkGray
}

function Run {
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [Parameter(Mandatory = $true)][string[]]$Arguments
    )

    Write-Host "    $FilePath $($Arguments -join ' ')" -ForegroundColor DarkGray
    & $FilePath @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code $LASTEXITCODE`: $FilePath $($Arguments -join ' ')"
    }
}

if ($env:OS -ne "Windows_NT") {
    throw "setup_windows.ps1 must be run on Windows. Use the Linux instructions in README.md instead."
}

Write-Step "DriveMind Windows setup"
Write-Note "Repository: $Root"

# ---------------------------------------------------------------------------
# 1. uv (installs Python 3.10 and packages without requiring admin rights)
# ---------------------------------------------------------------------------
Write-Step "Checking uv"
$UvCommand = Get-Command uv -ErrorAction SilentlyContinue
if ($null -eq $UvCommand) {
    $LocalUv = Join-Path $env:USERPROFILE ".local\bin\uv.exe"
    if (-not (Test-Path -LiteralPath $LocalUv)) {
        Write-Note "uv not found. Downloading the official installer..."
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        $UvInstaller = Join-Path $env:TEMP "uv-install.ps1"
        Invoke-WebRequest -UseBasicParsing -Uri "https://astral.sh/uv/install.ps1" -OutFile $UvInstaller
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $UvInstaller
        if ($LASTEXITCODE -ne 0) {
            throw "The uv installer failed with exit code $LASTEXITCODE."
        }
    }

    if (-not (Test-Path -LiteralPath $LocalUv)) {
        throw "uv was not found after installation. Expected it at $LocalUv."
    }
    $env:Path = "$(Split-Path -Parent $LocalUv);$env:Path"
    $UvCommand = Get-Command uv -ErrorAction SilentlyContinue
    if ($null -eq $UvCommand) {
        throw "uv is installed but cannot be found on PATH."
    }
}
$Uv = $UvCommand.Source
Write-Note "uv: $Uv"

# ---------------------------------------------------------------------------
# 2. Python 3.10 virtual environment
# ---------------------------------------------------------------------------
Write-Step "Preparing Python 3.10 virtual environment"
Run $Uv -Arguments @("python", "install", "3.10")

if ($Recreate -and (Test-Path -LiteralPath $Venv)) {
    Write-Note "Removing existing .venv (requested by -Recreate)"
    Remove-Item -LiteralPath $Venv -Recurse -Force
}

if (Test-Path -LiteralPath $Venv) {
    if (-not (Test-Path -LiteralPath $Python)) {
        throw "Existing .venv is not a Windows virtual environment. Delete '$Venv' or rerun with -Recreate."
    }
    Write-Note "Reusing existing .venv"
} else {
    Run $Uv -Arguments @("venv", "--python", "3.10", $Venv)
}

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Python executable was not created at $Python."
}
$PythonVersion = & $Python -c "import sys; print(sys.version.split()[0])"
if (-not $PythonVersion.StartsWith("3.10.")) {
    throw "The virtual environment uses Python $PythonVersion, but this project targets Python 3.10. Rerun with -Recreate."
}
Write-Note "Python: $PythonVersion"

# ---------------------------------------------------------------------------
# 3. PyTorch (CPU or CUDA)
# ---------------------------------------------------------------------------
if ($TorchBackend -eq "auto") {
    $NvidiaSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($null -ne $NvidiaSmi) {
        $TorchBackend = "cu126"
        Write-Note "NVIDIA GPU detected; using the CUDA 12.6 PyTorch build."
        try {
            & nvidia-smi "--query-gpu=name,driver_version" "--format=csv,noheader"
        } catch {
            Write-Note "Could not query nvidia-smi; continuing with CUDA build."
        }
    } else {
        $TorchBackend = "cpu"
        Write-Note "No NVIDIA GPU detected; using the CPU PyTorch build."
    }
}

Write-Step "Installing PyTorch ($TorchBackend)"
Run $Uv -Arguments @("pip", "install", "--python", $Python, "--torch-backend", $TorchBackend, "torch==2.14.1")

# ---------------------------------------------------------------------------
# 4. Pinned project/MetaDrive dependencies
# ---------------------------------------------------------------------------
Write-Step "Installing pinned dependencies"
$Requirements = Join-Path $Root "requirements-windows.txt"
if (-not (Test-Path -LiteralPath $Requirements)) {
    throw "Missing requirements file: $Requirements"
}
Run $Uv -Arguments @("pip", "install", "--python", $Python, "-r", $Requirements)

# ---------------------------------------------------------------------------
# 5. Download the exact MetaDrive source used by the project
# ---------------------------------------------------------------------------
Write-Step "Preparing MetaDrive source"
$MetaDrivePackage = Join-Path $MetaDriveRoot "metadrive"
$MetaDriveMarker = Join-Path $MetaDrivePackage "pull_asset.py"

if (-not (Test-Path -LiteralPath $MetaDriveMarker)) {
    if (Test-Path -LiteralPath $MetaDriveRoot) {
        throw "The 'metadrive' folder exists but is incomplete. Delete '$MetaDriveRoot' and rerun the setup."
    }

    $MetaDriveZip = Join-Path $env:TEMP "drivemind-metadrive-$MetaDriveCommit.zip"
    $ExtractRoot = Join-Path $env:TEMP "drivemind-metadrive-extract"

    Write-Note "Downloading MetaDrive commit $MetaDriveCommit..."
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    Invoke-WebRequest -UseBasicParsing -Uri $MetaDriveArchive -OutFile $MetaDriveZip

    if (Test-Path -LiteralPath $ExtractRoot) {
        Remove-Item -LiteralPath $ExtractRoot -Recurse -Force
    }
    Expand-Archive -LiteralPath $MetaDriveZip -DestinationPath $ExtractRoot -Force

    $ExtractedRepo = Get-ChildItem -LiteralPath $ExtractRoot -Directory | Select-Object -First 1
    if ($null -eq $ExtractedRepo) {
        throw "Could not find the extracted MetaDrive repository in $ExtractRoot."
    }

    Move-Item -LiteralPath $ExtractedRepo.FullName -Destination $MetaDriveRoot
    Remove-Item -LiteralPath $MetaDriveZip -Force
    Remove-Item -LiteralPath $ExtractRoot -Recurse -Force
} else {
    Write-Note "Using existing MetaDrive source at $MetaDriveRoot"
}

# ---------------------------------------------------------------------------
# 6. Apply the local MetaDrive uint8 image-observation fix
# ---------------------------------------------------------------------------
Write-Step "Applying MetaDrive image-observation patch"
$PatchFile = Join-Path $env:TEMP "drivemind_patch_metadrive.py"
$PatchCode = @'
from pathlib import Path
import sys

root = Path(sys.argv[1])
path = root / "metadrive" / "obs" / "image_obs.py"
if not path.exists():
    raise SystemExit(f"MetaDrive image observation file not found: {path}")

with path.open("r", encoding="utf-8", newline="") as handle:
    text = handle.read()
original = text
newline = "\r\n" if "\r\n" in text else "\n"
text = text.replace("\r\n", "\n")

# ImageStateObservation must reset its image stack. Upstream 0.4.3 never
# forwards reset to ImageObservation.
state_observe = '''    def observe(self, vehicle: BaseVehicle):
        return {self.IMAGE: self.img_obs.observe(), self.STATE: self.state_obs.observe(vehicle)}

    def destroy(self):
'''
state_reset = '''    def observe(self, vehicle: BaseVehicle):
        return {self.IMAGE: self.img_obs.observe(), self.STATE: self.state_obs.observe(vehicle)}

    def reset(self, env, vehicle=None):
        self.img_obs.reset(env, vehicle)

    def destroy(self):
'''
if "self.img_obs.reset(env, vehicle)" not in text:
    if state_observe not in text:
        raise SystemExit("Could not find ImageStateObservation.observe()/destroy() block.")
    text = text.replace(state_observe, state_reset, 1)

# With norm_pixel=False the model contract is uint8. Upstream reset always
# allocates float32, which silently breaks the uint8 image stack.
old_reset = '''        self.state = np.zeros(self.observation_space.shape, dtype=np.float32)
        if self.enable_cuda:
'''
new_reset = '''        self.state = np.zeros(
            self.observation_space.shape,
            dtype=np.float32 if self.norm_pixel else np.uint8,
        )
        if self.enable_cuda:
'''
if old_reset in text:
    text = text.replace(old_reset, new_reset, 1)

required_markers = [
    "self.img_obs.reset(env, vehicle)",
    "dtype=np.float32 if self.norm_pixel else np.uint8",
]
missing = [marker for marker in required_markers if marker not in text]
if missing:
    raise SystemExit("MetaDrive patch did not apply completely; missing: " + ", ".join(missing))

updated = text.replace("\n", newline)
if updated != original:
    with path.open("w", encoding="utf-8", newline="") as handle:
        handle.write(updated)
    print(f"Patched {path}")
else:
    print(f"Already patched: {path}")
'@
Set-Content -LiteralPath $PatchFile -Value $PatchCode -Encoding UTF8
Run $Python -Arguments @($PatchFile, $MetaDriveRoot)

# ---------------------------------------------------------------------------
# 7. Install MetaDrive and this repository in editable mode
# ---------------------------------------------------------------------------
Write-Step "Installing MetaDrive and DriveMind"
Run $Uv -Arguments @("pip", "install", "--python", $Python, "--no-deps", "-e", $MetaDriveRoot)
Run $Uv -Arguments @("pip", "install", "--python", $Python, "--no-deps", "-e", $Root)

# ---------------------------------------------------------------------------
# 8. MetaDrive assets
# ---------------------------------------------------------------------------
if ($SkipAssets) {
    Write-Step "Skipping MetaDrive assets (-SkipAssets)"
    Write-Note "Later: .\.venv\Scripts\python.exe -m metadrive.pull_asset"
} else {
    $AssetVersion = Join-Path $MetaDrivePackage "assets\version.txt"
    if ($UpdateAssets -or -not (Test-Path -LiteralPath $AssetVersion)) {
        Write-Step "Downloading MetaDrive assets (about 170 MB)"
        if ($UpdateAssets) {
            Run $Python -Arguments @("-m", "metadrive.pull_asset", "--update")
        } else {
            Run $Python -Arguments @("-m", "metadrive.pull_asset")
        }
    } else {
        Write-Step "MetaDrive assets already present"
        Write-Note "Use -UpdateAssets to force a fresh download."
    }
}

# ---------------------------------------------------------------------------
# 9. Verification
# ---------------------------------------------------------------------------
Write-Step "Verifying imports"
$Check = "import torch, gymnasium, numpy, cv2, metadrive; from environments import DriveMindEnv; from vision.contract import PPO_IMAGE_SHAPE; print('torch:', torch.__version__); print('cuda available:', torch.cuda.is_available()); print('image contract:', PPO_IMAGE_SHAPE); print('DriveMindEnv: OK')"
Run $Python -Arguments @("-c", $Check)

if (-not $SkipTests) {
    Write-Step "Running config tests"
    Run $Python -Arguments @("-m", "pytest", "-q", "tests/test_config_validation.py")
}

Write-Step "Windows setup complete"
Write-Host ""
Write-Host "Activate the environment with either:" -ForegroundColor Green
Write-Host "  .\.venv\Scripts\Activate.ps1"
Write-Host "  .\.venv\Scripts\activate.bat"
Write-Host ""
Write-Host "Then verify a short run with:" -ForegroundColor Green
Write-Host "  python run_simulation.py"
Write-Host ""
Write-Host "PyTorch backend: $TorchBackend" -ForegroundColor Green
