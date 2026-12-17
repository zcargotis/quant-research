$log = "results_mt5\campaign6.log"
$err = "results_mt5\campaign6.err.log"
Start-Process -FilePath ".venv\Scripts\python.exe" `
    -ArgumentList "src\campaign.py" `
    -WindowStyle Hidden `
    -RedirectStandardOutput $log `
    -RedirectStandardError $err
Start-Sleep -Seconds 3
Get-Process python -ErrorAction SilentlyContinue | ForEach-Object {
    try {
        $cmd = (Get-CimInstance Win32_Process -Filter "ProcessId=$($_.Id)").CommandLine
        if ($cmd -match "campaign\.py") { Write-Host "campaign PID=$($_.Id)" }
    } catch {}
}
