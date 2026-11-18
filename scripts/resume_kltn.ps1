# Resume the v2 queue (E4/E5, rho0=1.0, rho_min=0.95) from whatever is on disk.
param([string]$OutputRoot = "runtime_kltn_v2")
Set-Location (Split-Path $PSScriptRoot)
Remove-Item "$OutputRoot/PAUSE" -ErrorAction SilentlyContinue
Start-Process powershell -WindowStyle Hidden -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','scripts/run_queue_kltn_v2.ps1' `
  -RedirectStandardOutput runtime_kltn_v2_queue.log -RedirectStandardError runtime_kltn_v2_queue.err
Write-Host "Resumed. Log: runtime_kltn_v2_queue.err"
