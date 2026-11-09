# Sequential queue: seeds x methods (fedavg=E2, hard=E4, soft=E5); 5 rounds each, resumable.
param([int[]]$Seeds = @(0,1,2), [string[]]$Methods = @("fedavg","hard","soft"), [int]$Rounds = 5)
Set-Location (Split-Path $PSScriptRoot)
foreach ($s in $Seeds) {
  foreach ($m in $Methods) {
    python run_fl_2client.py --method $m --seed $s --rounds $Rounds --influence
  }
}
