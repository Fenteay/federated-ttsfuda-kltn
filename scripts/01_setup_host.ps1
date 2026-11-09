# Setup script for Flower server on Windows host
# Installs dependencies and creates conda environment

param(
    [string]$EnvName = "fed_lung",
    [string]$PythonVersion = "3.11"
)

$ErrorActionPreference = "Stop"

Write-Host ""
Write-Host "=" * 70 -ForegroundColor Cyan
Write-Host "SETUP: Federated Lung TT-SFUDA on Windows Host".PadLeft(35 + "SETUP: Federated Lung TT-SFUDA on Windows Host".Length / 2) -ForegroundColor Cyan
Write-Host "=" * 70 -ForegroundColor Cyan

# Step 1: Check prerequisites
Write-Host ""
Write-Host "📋 Step 1: Checking prerequisites..." -ForegroundColor Yellow

$hasCondaConda = $null -ne (Get-Command conda -ErrorAction SilentlyContinue)
if (-not $hasConda) {
    Write-Host "❌ Conda not found. Please install Miniconda or Anaconda." -ForegroundColor Red
    Write-Host "   Download from: https://www.anaconda.com/products/miniconda" -ForegroundColor Gray
    exit 1
}
Write-Host "✅ Conda found" -ForegroundColor Green

# Step 2: Create conda environment
Write-Host ""
Write-Host "🔧 Step 2: Creating conda environment..." -ForegroundColor Yellow

$envExists = conda env list | Select-String -Pattern "^$EnvName\s"
if ($envExists) {
    Write-Host "⚠️  Environment '$EnvName' already exists" -ForegroundColor Yellow
    Write-Host "   Updating packages..." -ForegroundColor Gray
    conda activate $EnvName
    conda update -y python=$PythonVersion
} else {
    Write-Host "Creating new environment: $EnvName (Python $PythonVersion)" -ForegroundColor Gray
    conda create -y -n $EnvName python=$PythonVersion
    conda activate $EnvName
}

# Step 3: Install dependencies
Write-Host ""
Write-Host "📦 Step 3: Installing dependencies..." -ForegroundColor Yellow

# Upgrade pip
Write-Host "Upgrading pip..." -ForegroundColor Gray
python -m pip install --upgrade pip setuptools wheel -q

# Install Flower framework
Write-Host "Installing Flower framework..." -ForegroundColor Gray
pip install flwr==1.30.0 -q

# Install PyTorch
Write-Host "Installing PyTorch..." -ForegroundColor Gray
pip install torch torchvision -q

# Install other dependencies
Write-Host "Installing other dependencies..." -ForegroundColor Gray
pip install pyyaml filelock numpy pillow opencv-python albumentations scikit-image scikit-learn -q

Write-Host "✅ All dependencies installed" -ForegroundColor Green

# Step 4: Create directory structure
Write-Host ""
Write-Host "📂 Step 4: Creating directory structure..." -ForegroundColor Yellow

$dirs = @(
    "configs/clients",
    "data/jsrt/train/images",
    "data/jsrt/train/masks/0",
    "data/jsrt/test/images",
    "data/jsrt/test/masks",
    "data/montgomery/train/images",
    "data/montgomery/train/masks/0",
    "data/montgomery/test/images",
    "data/montgomery/test/masks",
    "data/shenzhen/train/images",
    "data/shenzhen/train/masks/0",
    "data/shenzhen/test/images",
    "data/shenzhen/test/masks",
    "checkpoints",
    "runtime/server",
    "runtime/jsrt",
    "runtime/montgomery",
    "runtime/shenzhen",
    "shared/gpu_lock",
    "scripts",
    "vendor"
)

foreach ($dir in $dirs) {
    if (-not (Test-Path $dir)) {
        New-Item -ItemType Directory -Path $dir -Force | Out-Null
        Write-Host "  ✓ $dir" -ForegroundColor Gray
    }
}
Write-Host "✅ Directory structure created" -ForegroundColor Green

# Step 5: Verify installation
Write-Host ""
Write-Host "🧪 Step 5: Verifying installation..." -ForegroundColor Yellow

python -c "import flwr; print('✅ Flower', flwr.__version__)" 2>&1
python -c "import torch; print('✅ PyTorch', torch.__version__)" 2>&1
python -c "import yaml; print('✅ PyYAML')" 2>&1
python -c "import filelock; print('✅ FileLock')" 2>&1

# Step 6: Test imports
Write-Host ""
Write-Host "🧪 Step 6: Testing fedttsfuda imports..." -ForegroundColor Yellow

$pythonPath = Get-Location
$env:PYTHONPATH = "$pythonPath"

python -c "from fedttsfuda import config, checkpoints, runner, server_app, client_app; print('✅ All modules imported successfully')" 2>&1

if ($LASTEXITCODE -eq 0) {
    Write-Host "✅ Module imports successful" -ForegroundColor Green
} else {
    Write-Host "⚠️  Module import check failed (may be expected if run from different directory)" -ForegroundColor Yellow
}

# Step 7: Print summary
Write-Host ""
Write-Host "=" * 70 -ForegroundColor Cyan
Write-Host "✅ SETUP COMPLETE".PadLeft(35 + "✅ SETUP COMPLETE".Length / 2) -ForegroundColor Cyan
Write-Host "=" * 70 -ForegroundColor Cyan

Write-Host ""
Write-Host "📋 Next steps:" -ForegroundColor Yellow
Write-Host "  1. Activate environment: conda activate $EnvName" -ForegroundColor Gray
Write-Host "  2. Copy data: Ensure data/<dataset>/{train,test}/ is populated" -ForegroundColor Gray
Write-Host "  3. Verify source model: ls checkpoints/shenzhen_unet_model.pth" -ForegroundColor Gray
Write-Host "  4. Copy vendor code: cp -r ..\Master\vendor\TT_SFUDA_2D vendor/" -ForegroundColor Gray
Write-Host "  5. Patch TT-SFUDA: python scripts/patch_official_ttsfuda.py --file vendor/TT_SFUDA_2D/tt_sfuda_2d.py" -ForegroundColor Gray
Write-Host "  6. Start server: python -m flwr.server.app_driver --app fedttsfuda.server_app:app" -ForegroundColor Gray
Write-Host "  7. Start clients: python -m flwr.client.app_driver --app fedttsfuda.client_app:app" -ForegroundColor Gray
Write-Host ""
