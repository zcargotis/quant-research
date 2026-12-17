# Build the MT5 dataset from history/*.hcc (fast, idempotent) and run the full
# optimisation grid on it. Results go to results_mt5/ and stream into the
# dashboard's "MT5 real data" tab live.
param([int]$Trials = 50)
$root = Split-Path -Parent $MyInvocation.MyCommand.Definition
$py = "$root\.venv\Scripts\python.exe"
Write-Host "Parsing MT5 history (.hcc) -> data\processed_mt5 ..." -ForegroundColor Cyan
& $py "$root\src\data\mt5_build.py"
Write-Host "Running optimisation grid on MT5 data ($Trials trials/combo)..." -ForegroundColor Cyan
& $py "$root\src\pipeline.py" --dataset mt5 --resume --trials $Trials
Write-Host "Done. Launch the dashboard with .\start_dashboard.ps1" -ForegroundColor Green
