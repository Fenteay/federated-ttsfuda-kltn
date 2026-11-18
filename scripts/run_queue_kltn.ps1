# Sequential queue: seeds x methods (fedavg=E2, hard=E4, soft=E5); 5 rounds each, resumable at client/round level.
# Finished runs return immediately, partly finished runs continue from the last saved client/round.
# Stops cleanly when <OutputRoot>/PAUSE exists (see pause_kltn.ps1). Resume = run the same command again.
param([int[]]$Seeds = @(0,1,2), [string[]]$Methods = @("fedavg","hard","soft"), [int]$Rounds = 5,
      [double]$Rho0 = 0.98, [double]$RhoMin = 0.90, [string]$OutputRoot = "runtime_kltn")
Set-Location (Split-Path $PSScriptRoot)
foreach ($s in $Seeds) {
  foreach ($m in $Methods) {
    if (Test-Path "$OutputRoot/PAUSE") { Write-Host "PAUSE file present, stopping before $m seed $s"; exit 3 }
    python run_fl_2client.py --method $m --seed $s --rounds $Rounds --influence --rho0 $Rho0 --rho-min $RhoMin --output-root $OutputRoot
    if ($LASTEXITCODE -eq 3) { exit 3 }
  }
}
