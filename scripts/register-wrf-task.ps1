# Phase 3 trial: register (or update) the nightly WRF task for the current
# user. Runs daily at 04:00 UTC, fixed in UTC so daylight saving never moves
# it: as the last 00 UTC GFS files come out (the run waits for them), and early
# enough that a 54 h run (~7.5 h) is stored before 12 UTC, the issue time the day-ahead model table
# scores. That is 23:00 at Beach in winter, 00:00 in summer.
# Only while this user is signed in (so no password is stored); wakes the PC
# if wake timers are allowed; starts late if the PC was off at the time.
param([string]$AtUtc = '04:00', [switch]$Experiments, [switch]$Watcher)
# -Experiments: the daytime physics screen instead (14:15 UTC, scripts/wrf-experiments.ps1).
# -Watcher: the background watcher that pauses WRF while a game is on
#   (scripts/wrf-watch.ps1), started at logon and kept running.
if ($Experiments -and $AtUtc -eq '04:00') { $AtUtc = '14:15' }

if ($Watcher) {
    $watch = Join-Path $PSScriptRoot 'wrf-watch.ps1'
    $action = New-ScheduledTaskAction -Execute 'conhost.exe' `
        -Argument "--headless powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -File `"$watch`""
    $trigger = New-ScheduledTaskTrigger -AtLogOn -User "$env:USERDOMAIN\$env:USERNAME"
    # No time limit; started again if it stops.
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
        -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew `
        -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1)
    $principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Limited
    Register-ScheduledTask -TaskName 'Nevis WRF watcher' -TaskPath '\Nevis\' -Action $action -Trigger $trigger `
        -Settings $settings -Principal $principal `
        -Description 'Pauses WRF while a game or heavy program runs; keeps it at low priority otherwise (config/wrf-watch.psd1)' -Force
    Start-ScheduledTask -TaskPath '\Nevis\' -TaskName 'Nevis WRF watcher'
    return
}

$script = Join-Path $PSScriptRoot ($(if ($Experiments) { 'wrf-experiments.ps1' } else { 'wrf-nightly.ps1' }))
$name = $(if ($Experiments) { 'Nevis WRF experiments' } else { 'Nevis WRF nightly' })
# Through a headless console: on Windows 11 with Windows Terminal as the
# default terminal, -WindowStyle Hidden still opens a terminal window, and
# closing that window kills the run (it did, 2026-12-04).
$action = New-ScheduledTaskAction -Execute 'conhost.exe' `
    -Argument "--headless powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -File `"$script`""
$trigger = New-ScheduledTaskTrigger -Daily -At '00:00'
# A trailing Z makes Task Scheduler hold the time in UTC ("synchronize across time zones").
$trigger.StartBoundary = (Get-Date).ToUniversalTime().ToString('yyyy-MM-dd') + "T$($AtUtc):00Z"
$settings = New-ScheduledTaskSettingsSet -WakeToRun -StartWhenAvailable -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Hours 14) -MultipleInstances IgnoreNew
$principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName $name -TaskPath '\Nevis\' -Action $action -Trigger $trigger `
    -Settings $settings -Principal $principal `
    -Description $(if ($Experiments) { 'PEAK physics screen: past nights re-run with one change, by day (docs/PHASE3-WRF.md)' } else { 'Phase 3 trial: WRF 9/3/1 km for Nevis, stored into the Unraid database (docs/PHASE3-WRF.md)' }) -Force
