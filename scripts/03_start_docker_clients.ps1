# Start Docker containers for 3 clients
# Requires: Flower SuperLink running on host + ServerApp running on host

param(
    [string]$ComposeFile = "docker-compose.yml"
)

Write-Host ""
Write-Host "=" * 70 -ForegroundColor Cyan
Write-Host "Starting Docker Clients (JSRT, Montgomery, Shenzhen)" -ForegroundColor Cyan
Write-Host "=" * 70 -ForegroundColor Cyan

Write-Host ""
Write-Host "Prerequisites:" -ForegroundColor Yellow
Write-Host "  ✅ Docker Desktop running" -ForegroundColor Gray
Write-Host "  ✅ WSL2 backend enabled" -ForegroundColor Gray
Write-Host "  ✅ GPU support enabled (docker run --gpus all)" -ForegroundColor Gray
Write-Host "  ✅ Flower SuperLink running on host (port 9092)" -ForegroundColor Gray
Write-Host "  ✅ ServerApp running on host" -ForegroundColor Gray

Write-Host ""
Write-Host "Checking Docker..." -ForegroundColor Yellow

try {
    $dockerVersion = docker --version
    Write-Host "✅ Docker: $dockerVersion" -ForegroundColor Green
} catch {
    Write-Host "❌ Docker not found or not running" -ForegroundColor Red
    exit 1
}

Write-Host ""
Write-Host "Building Docker images..." -ForegroundColor Yellow

docker compose -f $ComposeFile build

Write-Host ""
Write-Host "Starting containers..." -ForegroundColor Yellow
Write-Host "  • JSRT (SuperNode + ClientApp)" -ForegroundColor Gray
Write-Host "  • Montgomery (SuperNode + ClientApp)" -ForegroundColor Gray
Write-Host "  • Shenzhen (SuperNode + ClientApp)" -ForegroundColor Gray

docker compose -f $ComposeFile up -d

Write-Host ""
Write-Host "=" * 70 -ForegroundColor Cyan
Write-Host "✅ Docker containers started!" -ForegroundColor Green
Write-Host "=" * 70 -ForegroundColor Cyan

Write-Host ""
Write-Host "View logs:" -ForegroundColor Yellow
Write-Host "  docker compose -f $ComposeFile logs -f clientapp-jsrt" -ForegroundColor Gray
Write-Host "  docker compose -f $ComposeFile logs -f clientapp-montgomery" -ForegroundColor Gray
Write-Host "  docker compose -f $ComposeFile logs -f clientapp-shenzhen" -ForegroundColor Gray

Write-Host ""
Write-Host "Stop containers:" -ForegroundColor Yellow
Write-Host "  docker compose -f $ComposeFile down" -ForegroundColor Gray

Write-Host ""
Write-Host "Important:" -ForegroundColor Cyan
Write-Host "  • 3 clients run in PARALLEL (not sequential)" -ForegroundColor Gray
Write-Host "  • GPU lock file serializes TT-SFUDA access" -ForegroundColor Gray
Write-Host "  • Results in runtime/jsrt/, runtime/montgomery/, runtime/shenzhen/" -ForegroundColor Gray

Write-Host ""
