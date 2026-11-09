# Quick setup verification script
# Checks that all prerequisites are in place before running federation

param(
    [switch]$Verbose = $false
)

$ErrorActionPreference = "Continue"

Write-Host ""
Write-Host "=" * 70 -ForegroundColor Cyan
Write-Host "SETUP VERIFICATION".PadLeft(35 + "SETUP VERIFICATION".Length / 2) -ForegroundColor Cyan
Write-Host "=" * 70 -ForegroundColor Cyan

$checks = @(
    @{Name="Python"; Test={python --version}; Critical=$true},
    @{Name="Conda"; Test={conda --version}; Critical=$true},
    @{Name="PyTorch"; Test={python -c "import torch; print(torch.__version__)"}; Critical=$true},
    @{Name="Flower"; Test={python -c "import flwr; print(flwr.__version__)"}; Critical=$true},
    @{Name="PyYAML"; Test={python -c "import yaml"}; Critical=$false},
    @{Name="Filelock"; Test={python -c "import filelock"}; Critical=$false},
)

$checksData = @()

Write-Host ""
Write-Host "🔍 Checking dependencies:" -ForegroundColor Yellow
Write-Host ""

foreach ($check in $checks) {
    try {
        $output = Invoke-Expression $check.Test 2>&1
        $status = "✅"
        $checksData += @{Name=$check.Name; Status=$status; Output=$output}
        Write-Host "$status $($check.Name): $output" -ForegroundColor Green
    } catch {
        $status = if ($check.Critical) {"❌"} else {"⚠️ "}
        $checksData += @{Name=$check.Name; Status=$status; Output=$_.Exception.Message}
        Write-Host "$status $($check.Name): FAILED" -ForegroundColor Red
        if ($Verbose) {
            Write-Host "   Error: $($_.Exception.Message)" -ForegroundColor Gray
        }
    }
}

Write-Host ""
Write-Host "📂 Checking directory structure:" -ForegroundColor Yellow
Write-Host ""

$dirs = @(
    "configs",
    "configs/clients",
    "data",
    "checkpoints",
    "runtime",
    "shared/gpu_lock",
    "scripts",
    "vendor"
)

foreach ($dir in $dirs) {
    if (Test-Path $dir) {
        Write-Host "✅ $dir" -ForegroundColor Green
    } else {
        Write-Host "❌ $dir (missing)" -ForegroundColor Red
    }
}

Write-Host ""
Write-Host "📋 Checking configuration files:" -ForegroundColor Yellow
Write-Host ""

$configs = @(
    "configs/server.yaml",
    "configs/clients/jsrt.yaml",
    "configs/clients/montgomery.yaml",
    "configs/clients/shenzhen.yaml"
)

foreach ($config in $configs) {
    if (Test-Path $config) {
        Write-Host "✅ $config" -ForegroundColor Green
    } else {
        Write-Host "⚠️  $config (optional)" -ForegroundColor Yellow
    }
}

Write-Host ""
Write-Host "🫁 Checking lung data:" -ForegroundColor Yellow
Write-Host ""

$datasets = @("jsrt", "montgomery", "shenzhen")
foreach ($dataset in $datasets) {
    $trainImages = "data/$dataset/train/images"
    $trainMasks = "data/$dataset/train/masks/0"
    $testImages = "data/$dataset/test/images"
    $testMasks = "data/$dataset/test/masks"

    if (Test-Path $trainImages) {
        $count = (Get-ChildItem $trainImages -Filter "*.png" 2>/dev/null).Count
        Write-Host "✅ $dataset train: $count images" -ForegroundColor Green
    } else {
        Write-Host "⚠️  $dataset train images (missing)" -ForegroundColor Yellow
    }

    if (Test-Path $testImages) {
        $count = (Get-ChildItem $testImages -Filter "*.png" 2>/dev/null).Count
        Write-Host "✅ $dataset test: $count images" -ForegroundColor Green
    } else {
        Write-Host "⚠️  $dataset test images (missing)" -ForegroundColor Yellow
    }
}

Write-Host ""
Write-Host "🏷️  Checking checkpoints:" -ForegroundColor Yellow
Write-Host ""

if (Test-Path "checkpoints/shenzhen_unet_model.pth") {
    $size = (Get-Item "checkpoints/shenzhen_unet_model.pth").Length / 1MB
    Write-Host "✅ shenzhen_unet_model.pth ($([Math]::Round($size, 1)) MB)" -ForegroundColor Green
} else {
    Write-Host "❌ shenzhen_unet_model.pth (REQUIRED)" -ForegroundColor Red
}

Write-Host ""
Write-Host "📦 Checking vendor code:" -ForegroundColor Yellow
Write-Host ""

if (Test-Path "vendor/TT_SFUDA_2D/tt_sfuda_2d.py") {
    Write-Host "✅ vendor/TT_SFUDA_2D/tt_sfuda_2d.py" -ForegroundColor Green
    # Check if patched
    $content = Get-Content "vendor/TT_SFUDA_2D/tt_sfuda_2d.py"
    if ($content -match "--input-checkpoint") {
        Write-Host "✅ TT-SFUDA is patched" -ForegroundColor Green
    } else {
        Write-Host "⚠️  TT-SFUDA needs patching (run: python scripts/patch_official_ttsfuda.py)" -ForegroundColor Yellow
    }
} else {
    Write-Host "❌ vendor/TT_SFUDA_2D/tt_sfuda_2d.py (REQUIRED)" -ForegroundColor Red
    Write-Host "   Copy from: E:\Python\.Master\Master\vendor\TT_SFUDA_2D" -ForegroundColor Gray
}

Write-Host ""
Write-Host "=" * 70 -ForegroundColor Cyan
Write-Host "VERIFICATION COMPLETE".PadLeft(35 + "VERIFICATION COMPLETE".Length / 2) -ForegroundColor Cyan
Write-Host "=" * 70 -ForegroundColor Cyan

Write-Host ""
Write-Host "📝 Summary:" -ForegroundColor Yellow

$critical_missing = $checksData | Where-Object {$_.Status -eq "❌"} | Measure-Object | Select-Object -ExpandProperty Count

if ($critical_missing -eq 0) {
    Write-Host "✅ All critical checks passed!" -ForegroundColor Green
    Write-Host ""
    Write-Host "Next steps:" -ForegroundColor Yellow
    Write-Host "  1. Copy vendor code: cp -r ..\Master\vendor\TT_SFUDA_2D vendor/" -ForegroundColor Gray
    Write-Host "  2. Patch TT-SFUDA: python scripts/patch_official_ttsfuda.py --file vendor/TT_SFUDA_2D/tt_sfuda_2d.py" -ForegroundColor Gray
    Write-Host "  3. Run federation: . scripts/04_run_federation.ps1 -Stage all" -ForegroundColor Gray
} else {
    Write-Host "⚠️  $critical_missing critical issues found" -ForegroundColor Red
    Write-Host "   Fix missing dependencies before proceeding" -ForegroundColor Gray
}

Write-Host ""
