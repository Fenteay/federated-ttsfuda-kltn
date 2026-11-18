# Pause the v2 queue. Default = graceful: finish the client currently adapting (<=15 min), then stop.
# -Now = kill the whole process tree immediately (loses only the client run in progress).
param([switch]$Now, [string]$OutputRoot = "runtime_kltn_v2")
Set-Location (Split-Path $PSScriptRoot)
New-Item -ItemType Directory -Force $OutputRoot | Out-Null
New-Item -ItemType File -Force "$OutputRoot/PAUSE" | Out-Null
if ($Now) {
  Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'run_queue_kltn|run_fl_2client|tt_sfuda_2d' } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
  Write-Host "Killed. Resume with scripts/resume_kltn.ps1"
} else { Write-Host "PAUSE requested; the queue stops at the next safe point. Resume with scripts/resume_kltn.ps1" }
