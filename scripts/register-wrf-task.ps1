# Phase 3 trial: register (or update) the nightly WRF task for the current
# user. Runs daily at 04:15 UTC, fixed in UTC so daylight saving never moves
# it: just after the 00 UTC GFS is complete, and early enough that a 54 h run
# (~7.2 h) is stored before 12 UTC, the issue time the day-ahead model table
# scores. That is 23:15 at Beach in winter, 00:15 in summer.
# Only while this user is signed in (so no password is stored); wakes the PC
# if wake timers are allowed; starts late if the PC was off at the time.
param([string]$AtUtc = '04:15')

$script = Join-Path $PSScriptRoot 'wrf-nightly.ps1'
$action = New-ScheduledTaskAction -Execute 'powershell.exe' `
    -Argument "-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$script`""
$trigger = New-ScheduledTaskTrigger -Daily -At '00:00'
# A trailing Z makes Task Scheduler hold the time in UTC ("synchronize across time zones").
$trigger.StartBoundary = (Get-Date).ToUniversalTime().ToString('yyyy-MM-dd') + "T$($AtUtc):00Z"
$settings = New-ScheduledTaskSettingsSet -WakeToRun -StartWhenAvailable -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Hours 14) -MultipleInstances IgnoreNew
$principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName 'Nevis WRF nightly' -TaskPath '\Nevis\' -Action $action -Trigger $trigger `
    -Settings $settings -Principal $principal `
    -Description 'Phase 3 trial: WRF 9/3/1 km for Nevis, stored into the Unraid database (docs/PHASE3-WRF.md)' -Force
