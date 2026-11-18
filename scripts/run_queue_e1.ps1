# E1 (local TT-SFUDA, no FL) for seeds; resumable; stops on <root>/PAUSE.
param([int[]]$Seeds = @(0,1,2), [int]$Rounds = 5, [string]$OutputRoot = "runtime_kltn_v2")
Set-Location (Split-Path $PSScriptRoot)
foreach ($s in $Seeds) {
  if (Test-Path "$OutputRoot/PAUSE") { exit 3 }
  python run_local_e1.py --seed $s --rounds $Rounds --output-root $OutputRoot
  if ($LASTEXITCODE -eq 3) { exit 3 }
}
