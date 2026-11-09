# Main orchestration script for federated learning
# Runs setup → server → clients → evaluation

param(
    [string]$Stage = "all",  # all, setup, server, clients, test, eval
    [int]$NumRounds = 5
)

$ErrorActionPreference = "Stop"

function Write-Section {
    param([string]$Title)
    Write-Host ""
    Write-Host "=" * 70 -ForegroundColor Cyan
    Write-Host $Title.PadLeft(35 + $Title.Length / 2) -ForegroundColor Cyan
    Write-Host "=" * 70 -ForegroundColor Cyan
}

function Write-Step {
    param([string]$Message)
    Write-Host ""
    Write-Host "📋 $Message" -ForegroundColor Yellow
}

function Write-Success {
    param([string]$Message)
    Write-Host "✅ $Message" -ForegroundColor Green
}

function Write-Error-Custom {
    param([string]$Message)
    Write-Host "❌ $Message" -ForegroundColor Red
}

Write-Section "🫁 FEDERATED LUNG TT-SFUDA ORCHESTRATION"

Write-Host ""
Write-Host "⚙️  Configuration:" -ForegroundColor Yellow
Write-Host "  Stage:      $Stage" -ForegroundColor Gray
Write-Host "  Num Rounds: $NumRounds" -ForegroundColor Gray
Write-Host "  Timestamp:  $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" -ForegroundColor Gray
Write-Host ""

# Stage 1: Setup
if ($Stage -eq "all" -or $Stage -eq "setup") {
    Write-Section "STAGE 1: SETUP"

    Write-Step "Setting up host environment..."
    Write-Host "  Running: scripts/01_setup_host.ps1" -ForegroundColor Gray

    if (-not (Test-Path "scripts/01_setup_host.ps1")) {
        Write-Error-Custom "Setup script not found: scripts/01_setup_host.ps1"
        exit 1
    }

    & "scripts/01_setup_host.ps1"

    if ($LASTEXITCODE -ne 0) {
        Write-Error-Custom "Setup failed!"
        exit 1
    }

    Write-Success "Setup completed"
}

# Stage 2: Test single client (optional)
if ($Stage -eq "test") {
    Write-Section "STAGE: LOCAL TEST (SINGLE CLIENT)"

    Write-Step "Testing single client without federation..."
    Write-Host "  Config: configs/clients/jsrt.yaml" -ForegroundColor Gray
    Write-Host "  Command: python local_run.py --config configs/clients/jsrt.yaml --round 1" -ForegroundColor Gray

    python local_run.py --config configs/clients/jsrt.yaml --round 1

    if ($LASTEXITCODE -ne 0) {
        Write-Error-Custom "Local test failed!"
        exit 1
    }

    Write-Success "Local test completed"
    Write-Host ""
    Write-Host "💡 Local test successful! Ready to run federation." -ForegroundColor Green
    exit 0
}

# Stage 3: Start server
if ($Stage -eq "all" -or $Stage -eq "server") {
    Write-Section "STAGE 2: START SERVER"

    Write-Step "Starting Flower server..."
    Write-Host "  Command: python -m flwr.server.app_driver --app fedttsfuda.server_app:app" -ForegroundColor Gray
    Write-Host "  Note: Run this in a separate terminal" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "  Terminal 1 (Server):" -ForegroundColor Cyan
    Write-Host "    cd $((Get-Location).Path)" -ForegroundColor Gray
    Write-Host "    conda activate fed_lung" -ForegroundColor Gray
    Write-Host "    python -m flwr.server.app_driver --app fedttsfuda.server_app:app --config-path configs/server.yaml" -ForegroundColor Gray
    Write-Host ""

    exit 0  # User must start server manually
}

# Stage 4: Start clients
if ($Stage -eq "all" -or $Stage -eq "clients") {
    Write-Section "STAGE 3: START CLIENTS"

    Write-Step "Starting Flower clients (sequential)..."
    Write-Host "  Command: scripts/03_start_clients.ps1" -ForegroundColor Gray
    Write-Host ""
    Write-Host "  Terminal 2 (Clients):" -ForegroundColor Cyan
    Write-Host "    cd $((Get-Location).Path)" -ForegroundColor Gray
    Write-Host "    conda activate fed_lung" -ForegroundColor Gray
    Write-Host "    . scripts/03_start_clients.ps1" -ForegroundColor Gray
    Write-Host ""

    exit 0  # User must start clients manually
}

# Stage 5: Evaluate
if ($Stage -eq "eval") {
    Write-Section "STAGE: EVALUATION"

    Write-Step "Evaluating federation results..."
    Write-Host "  Checking output files..." -ForegroundColor Gray

    $resultsDir = "runtime"
    if (-not (Test-Path $resultsDir)) {
        Write-Error-Custom "Results directory not found: $resultsDir"
        exit 1
    }

    Write-Success "Evaluation results:"
    Write-Host ""
    Write-Host "📊 Server:" -ForegroundColor Yellow
    Get-ChildItem "$resultsDir/server" -Recurse -Filter "global_model.pth" | ForEach-Object {
        Write-Host "  $($_.FullName)" -ForegroundColor Gray
    }

    Write-Host ""
    Write-Host "📊 Clients:" -ForegroundColor Yellow
    foreach ($client in @("jsrt", "montgomery", "shenzhen")) {
        $metricsFile = "$resultsDir/$client/*/adaptation_metrics.json"
        Get-ChildItem $metricsFile -ErrorAction SilentlyContinue | ForEach-Object {
            Write-Host "  $client: $($_.FullName)" -ForegroundColor Gray
        }
    }

    exit 0
}

# Default: Print instructions
if ($Stage -eq "all") {
    Write-Section "📖 MANUAL INSTRUCTIONS"

    Write-Host ""
    Write-Host "✅ Setup completed. Now run federation manually in separate terminals:" -ForegroundColor Green
    Write-Host ""

    Write-Host "🔷 Terminal 1 - Start Server:" -ForegroundColor Cyan
    Write-Host "  cd $((Get-Location).Path)" -ForegroundColor Gray
    Write-Host "  conda activate fed_lung" -ForegroundColor Gray
    Write-Host "  python -m flwr.server.app_driver --app fedttsfuda.server_app:app --config-path configs/server.yaml" -ForegroundColor Gray
    Write-Host ""

    Write-Host "🔷 Terminal 2 - Start Clients:" -ForegroundColor Cyan
    Write-Host "  cd $((Get-Location).Path)" -ForegroundColor Gray
    Write-Host "  conda activate fed_lung" -ForegroundColor Gray
    Write-Host "  . scripts/03_start_clients.ps1" -ForegroundColor Gray
    Write-Host ""

    Write-Host "🔷 Optional: Test Single Client First:" -ForegroundColor Cyan
    Write-Host "  cd $((Get-Location).Path)" -ForegroundColor Gray
    Write-Host "  conda activate fed_lung" -ForegroundColor Gray
    Write-Host "  python local_run.py --config configs/clients/jsrt.yaml --round 1" -ForegroundColor Gray
    Write-Host ""

    Write-Host "=" * 70 -ForegroundColor Cyan
}

Write-Host ""
Write-Host "📞 Need help?" -ForegroundColor Yellow
Write-Host "  - Read: README.md (complete guide)" -ForegroundColor Gray
Write-Host "  - Learn: federated_lung_learning_guide.md (concepts)" -ForegroundColor Gray
Write-Host "  - Check logs: cat runtime/<client>/round_001/tt_sfuda.log" -ForegroundColor Gray
Write-Host ""
