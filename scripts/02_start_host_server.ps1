# Start Flower server on Windows host
# This coordinates with Docker containers via SuperLink

param(
    [string]$ModelCheckpoint = "checkpoints/shenzhen_unet_model.pth"
)

Write-Host ""
Write-Host "=" * 70 -ForegroundColor Cyan
Write-Host "Starting Flower SuperLink + Server on Host" -ForegroundColor Cyan
Write-Host "=" * 70 -ForegroundColor Cyan

Write-Host ""
Write-Host "Prerequisites:" -ForegroundColor Yellow
Write-Host "  • Windows host (not Docker)" -ForegroundColor Gray
Write-Host "  • Python 3.10+ with Flower 1.30.0 installed" -ForegroundColor Gray
Write-Host "  • Port 9091, 9092, 9093 available" -ForegroundColor Gray

Write-Host ""
Write-Host "Starting..." -ForegroundColor Yellow

# Check if ports are available
$ports = @(9091, 9092, 9093)
foreach ($port in $ports) {
    $listening = netstat -ano | findstr ":$port" | Select-String "LISTENING"
    if ($listening) {
        Write-Host "⚠️  Port $port already in use" -ForegroundColor Yellow
    } else {
        Write-Host "✅ Port $port available" -ForegroundColor Green
    }
}

Write-Host ""
Write-Host "Step 1: Start Flower SuperLink" -ForegroundColor Yellow
Write-Host ""
Write-Host "Command:" -ForegroundColor Gray
Write-Host "flower-superlink --insecure" -ForegroundColor Gray
Write-Host ""
Write-Host "This starts:" -ForegroundColor Gray
Write-Host "  • SuperLink on 127.0.0.1:9091 (driver)" -ForegroundColor Gray
Write-Host "  • SuperLink on 127.0.0.1:9092 (clients)" -ForegroundColor Gray
Write-Host "  • SuperLink on 127.0.0.1:9093 (monitor)" -ForegroundColor Gray
Write-Host ""

Write-Host "Step 2: In another terminal, start ServerApp" -ForegroundColor Yellow
Write-Host ""
Write-Host "Command:" -ForegroundColor Gray
Write-Host "python run_server_simple.py" -ForegroundColor Gray
Write-Host ""

Write-Host "Step 3: In yet another terminal, start Docker containers" -ForegroundColor Yellow
Write-Host ""
Write-Host "Command:" -ForegroundColor Gray
Write-Host "docker compose up -d" -ForegroundColor Gray
Write-Host ""

Write-Host "=" * 70 -ForegroundColor Cyan
Write-Host "READY TO START SERVER" -ForegroundColor Green
Write-Host "=" * 70 -ForegroundColor Cyan
Write-Host ""
Write-Host "TERMINAL 1 (SuperLink):" -ForegroundColor Yellow
Write-Host "  flower-superlink --insecure" -ForegroundColor Gray
Write-Host ""
Write-Host "TERMINAL 2 (Server):" -ForegroundColor Yellow
Write-Host "  python run_server_simple.py" -ForegroundColor Gray
Write-Host ""
Write-Host "TERMINAL 3 (Docker):" -ForegroundColor Yellow
Write-Host "  docker compose up -d" -ForegroundColor Gray
Write-Host ""
