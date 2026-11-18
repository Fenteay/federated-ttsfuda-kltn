# H1 extra seeds: E2 (fedavg) then E1 (local) for seeds 3,4. Stops on runtime_kltn_v2/PAUSE (exit 3). Rerun to resume.
& "$PSScriptRoot/run_queue_kltn.ps1" -Seeds @(3,4) -Methods @("fedavg") -Rho0 1.0 -RhoMin 0.95 -OutputRoot runtime_kltn_v2
if ($LASTEXITCODE -eq 3) { exit 3 }
& "$PSScriptRoot/run_queue_e1.ps1" -Seeds @(3,4)
