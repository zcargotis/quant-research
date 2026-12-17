<#
Starts the Quant Research dashboard in the background (detached), so it
survives even if this terminal closes, and opens it in your browser.

Usage:  right-click -> "Run with PowerShell", or from a shell:
    powershell -ExecutionPolicy Bypass -File start_dashboard.ps1
#>

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$logOut = Join-Path $PSScriptRoot "results_mt5\dashboard.log"
$logErr = Join-Path $PSScriptRoot "results_mt5\dashboard.err.log"

# Kill any process already bound to 8501 so we don't collide with a stale run.
$existing = Get-NetTCPConnection -LocalPort 8501 -ErrorAction SilentlyContinue
if ($existing) {
    $existing | Select-Object -ExpandProperty OwningProcess -Unique | ForEach-Object {
        Write-Host "Stopping existing process on port 8501 (PID $_)..."
        Stop-Process -Id $_ -Force -ErrorAction SilentlyContinue
    }
    Start-Sleep -Seconds 1
}

Write-Host "Starting Streamlit dashboard..."
Start-Process -FilePath $venvPython `
    -ArgumentList "-m", "streamlit", "run", "dashboard\app.py" `
    -WindowStyle Hidden `
    -RedirectStandardOutput $logOut `
    -RedirectStandardError $logErr

Write-Host "Waiting for it to come up..."
$ok = $false
for ($i = 0; $i -lt 30; $i++) {
    Start-Sleep -Seconds 1
    try {
        $resp = Invoke-WebRequest -Uri "http://localhost:8501/_stcore/health" -UseBasicParsing -TimeoutSec 2
        if ($resp.StatusCode -eq 200) { $ok = $true; break }
    } catch {}
}

if ($ok) {
    Write-Host "Dashboard is up: http://localhost:8501"
    Start-Process "http://localhost:8501"
} else {
    Write-Host "Dashboard did not respond in time. Check $logErr for errors."
}
