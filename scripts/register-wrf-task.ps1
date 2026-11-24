# Phase 3 trial: register (or update) the nightly WRF task for the current
# user. Runs at 00:15 local time, only while this user is signed in (so no
# password is stored), wakes the PC if wake timers are allowed, and starts
# late if the PC was off at 00:15. 00:15 at Beach is 05:15 UTC in winter and
# 04:15 UTC in summer, both after the 00 UTC GFS is complete.
param([string]$At = '00:15')

$script = Join-Path $PSScriptRoot 'wrf-nightly.ps1'
$action = New-ScheduledTaskAction -Execute 'powershell.exe' `
    -Argument "-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$script`""
$trigger = New-ScheduledTaskTrigger -Daily -At $At
$settings = New-ScheduledTaskSettingsSet -WakeToRun -StartWhenAvailable -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Hours 14) -MultipleInstances IgnoreNew
$principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName 'Nevis WRF nightly' -TaskPath '\Nevis\' -Action $action -Trigger $trigger `
    -Settings $settings -Principal $principal `
    -Description 'Phase 3 trial: WRF 9/3/1 km for Nevis, stored into the Unraid database (docs/PHASE3-WRF.md)' -Force
