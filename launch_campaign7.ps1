## Campaign 7 — maximise WF-OOS ML Sharpe (>=3 trades/week), results_mt5_sharpe/
$dir = "results_mt5_sharpe"
New-Item -ItemType Directory -Force $dir | Out-Null
$log = "$dir\campaign7.log"
$err = "$dir\campaign7.err.log"
Start-Process -FilePath ".venv\Scripts\python.exe" `
    -ArgumentList "src\campaign_sharpe.py" `
    -WindowStyle Hidden `
    -RedirectStandardOutput $log `
    -RedirectStandardError $err
Start-Sleep -Seconds 3
Get-Process python -ErrorAction SilentlyContinue | ForEach-Object {
    try {
        $cmd = (Get-CimInstance Win32_Process -Filter "ProcessId=$($_.Id)").CommandLine
        if ($cmd -match "campaign_sharpe\.py") { Write-Host "campaign7 PID=$($_.Id)" }
    } catch {}
}
