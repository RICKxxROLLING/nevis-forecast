# Manual switch for the WRF watcher (scripts/wrf-watch.ps1): run once to
# pause WRF, again to let it resume. Pin a shortcut to it, or give it a hotkey.
$dir = Join-Path $env:LOCALAPPDATA 'Nevis'
New-Item -ItemType Directory -Force -Path $dir | Out-Null
$flag = Join-Path $dir 'pause-wrf'
if (Test-Path $flag) {
    Remove-Item $flag
    Write-Host 'WRF will resume within 3 minutes.'
} else {
    New-Item -ItemType File -Path $flag | Out-Null
    Write-Host 'WRF paused (within 10 seconds). Run this again to resume.'
}
Start-Sleep -Seconds 2
