# Keep the 24/7 hunter (and dashboard) alive, launched so they SURVIVE the
# launching session closing. Processes started via Start-Process from an
# interactive session (Claude Code / RustDesk) are in that session's job object
# and get killed when it closes — which is what kept killing everything. WMI
# Win32_Process.Create spawns under WmiPrvSE instead, fully detached, so they
# persist. Starts each only if not already running (never double-launched).
$qr = "C:\Users\vcargotis\Favorites\Downloads\Quant Research"

function Running($pat) {
    [bool](Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -match $pat })
}
function StartDetached($cmd) {
    Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
        CommandLine = "cmd /c `"$cmd`""; CurrentDirectory = $qr } | Out-Null
}

if (-not (Running 'hunt_forever')) { StartDetached "$qr\run_hunter.cmd" }
if (-not (Running '8501'))         { StartDetached "$qr\run_dashboard.cmd" }
