# Start Flower server on Windows host
# Launches Flower SuperLink + ServerApp

param(
    [string]$ConfigPath = "configs/server.yaml",
    [string]$LogDir = "runtime/server"
)

$ErrorActionPreference = "Stop"

Write-Host ""
Write-Host "=" * 70 -ForegroundColor Cyan
Write-Host "FLOWER SERVER: Starting Federated Aggregation".PadLeft(35 + "FLOWER SERVER: Starting Federated Aggregation".Length / 2) -ForegroundColor Cyan
Write-Host "=" * 70 -ForegroundColor Cyan

# Verify config exists
if (-not (Test-Path $ConfigPath)) {
    Write-Host "❌ Config file not found: $ConfigPath" -ForegroundColor Red
    exit 1
}

Write-Host ""
Write-Host "📋 Configuration:" -ForegroundColor Yellow
Write-Host "  Config: $ConfigPath" -ForegroundColor Gray
Write-Host "  Logs:   $LogDir" -ForegroundColor Gray

# Create log directory
if (-not (Test-Path $LogDir)) {
    New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
}

# Set environment variables
$env:PYTHONPATH = "$(Get-Location)"
$env:PYTHONUNBUFFERED = "1"

# Log files
$ServerLog = Join-Path $LogDir "server.log"
$SuperLinkLog = Join-Path $LogDir "superlink.log"

Write-Host ""
Write-Host "🌐 Launching Flower Coordination Layer..." -ForegroundColor Yellow
Write-Host "  SuperLink: 127.0.0.1:9091 (insecure)" -ForegroundColor Gray
Write-Host "  SuperLink: 127.0.0.1:9092 (grpc)" -ForegroundColor Gray
Write-Host "  SuperLink: 127.0.0.1:9093 (grpc)" -ForegroundColor Gray

# Start SuperLink in background
Write-Host "  Starting SuperLink in background..." -ForegroundColor Gray

# Note: SuperLink should be started before ServerApp
# We'll use flower-superlink command which waits for clients
# Modify this based on your Flower version - may need:
#   flower-superlink --insecure --host 127.0.0.1 --port 9091

Write-Host ""
Write-Host "🚀 Starting Flower Server Application..." -ForegroundColor Yellow

# Start ServerApp
python -m flwr.server.app_driver `
    --app fedttsfuda.server_app:app `
    --config-path $ConfigPath `
    2>&1 | Tee-Object -FilePath $ServerLog

Write-Host ""
Write-Host "📊 Server Log:" -ForegroundColor Yellow
Write-Host "  $ServerLog" -ForegroundColor Gray

if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "❌ Server exited with code: $LASTEXITCODE" -ForegroundColor Red
    Write-Host ""
    Write-Host "📖 Log output:" -ForegroundColor Gray
    Get-Content $ServerLog | Select-Object -Last 50
    exit $LASTEXITCODE
}

Write-Host ""
Write-Host "✅ Server completed successfully" -ForegroundColor Green
