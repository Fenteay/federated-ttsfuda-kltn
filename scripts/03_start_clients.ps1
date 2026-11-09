# Start Flower clients (sequential)
# Launches each client one at a time to respect GPU lock

param(
    [string[]]$Clients = @("jsrt", "montgomery", "shenzhen"),
    [string]$LogDir = "runtime",
    [string]$ServerAddress = "127.0.0.1:8080"
)

$ErrorActionPreference = "Continue"

Write-Host ""
Write-Host "=" * 70 -ForegroundColor Cyan
Write-Host "FLOWER CLIENTS: Starting Federated Clients" -ForegroundColor Cyan
Write-Host "=" * 70 -ForegroundColor Cyan

# Verify server is running
Write-Host ""
Write-Host "Checking server availability..." -ForegroundColor Yellow

$maxRetries = 5
$retries = 0
while ($retries -lt $maxRetries) {
    try {
        $response = Test-Connection -ComputerName "127.0.0.1" -Port 8080 -ErrorAction Stop
        Write-Host "✅ Server is reachable at $ServerAddress" -ForegroundColor Green
        break
    } catch {
        $retries++
        if ($retries -lt $maxRetries) {
            Write-Host "Waiting for server... (attempt $retries/$maxRetries)" -ForegroundColor Yellow
            Start-Sleep -Seconds 2
        } else {
            Write-Host "⚠️  Server not responding at $ServerAddress" -ForegroundColor Yellow
            Write-Host "   (May start working once server is running)" -ForegroundColor Gray
        }
    }
}

# Set environment variables
$env:PYTHONPATH = "$(Get-Location)"
$env:PYTHONUNBUFFERED = "1"

# Create log directories
foreach ($client in $Clients) {
    $clientLogDir = Join-Path $LogDir $client
    if (-not (Test-Path $clientLogDir)) {
        New-Item -ItemType Directory -Path $clientLogDir -Force | Out-Null
    }
}

Write-Host ""
Write-Host "Starting clients (sequential - GPU lock):" -ForegroundColor Yellow
Write-Host "  Server: $ServerAddress" -ForegroundColor Gray

$clientList = $Clients -join ", "
Write-Host "  Clients: $clientList" -ForegroundColor Gray
Write-Host ""

# Start each client sequentially
$clientNumber = 1
foreach ($client in $Clients) {
    $configPath = "configs/clients/$client.yaml"

    if (-not (Test-Path $configPath)) {
        Write-Host "⚠️  Config not found: $configPath (skipping)" -ForegroundColor Yellow
        continue
    }

    Write-Host "[Client $clientNumber/$($Clients.Count)] Starting: $client" -ForegroundColor Cyan
    Write-Host "  Config: $configPath" -ForegroundColor Gray
    Write-Host "  Logs: $(Join-Path $LogDir $client)" -ForegroundColor Gray
    Write-Host ""

    # Set client config path
    $env:CLIENT_CONFIG_PATH = (Resolve-Path $configPath).Path

    # Start client using Flower 1.30.0 compatible script
    python run_client_v1.py `
        --client-id "$client-001" `
        --server-address $ServerAddress `
        --config $configPath

    if ($LASTEXITCODE -eq 0) {
        Write-Host "✅ Client $client completed" -ForegroundColor Green
    } else {
        Write-Host "⚠️  Client $client exited with code $LASTEXITCODE" -ForegroundColor Yellow
    }

    Write-Host ""
    $clientNumber++
    Write-Host "---" * 23 -ForegroundColor Gray
    Write-Host ""
}

Write-Host "=" * 70 -ForegroundColor Cyan
Write-Host "ALL CLIENTS COMPLETED" -ForegroundColor Green
Write-Host "=" * 70 -ForegroundColor Cyan

Write-Host ""
Write-Host "Check results:" -ForegroundColor Yellow
Write-Host "  Server metrics: runtime/server/round_*/global_model.pth" -ForegroundColor Gray
Write-Host "  Client logs: runtime/*/round_*/tt_sfuda.log" -ForegroundColor Gray
Write-Host ""
