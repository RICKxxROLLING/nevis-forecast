# Phase 3 trial: Windows Task Scheduler entry point for the nightly WRF run.
# Keeps the PC from sleeping while WSL runs scripts/wrf-nightly.sh (about
# 6.5 h), then lets it sleep again. Register it with
# scripts/register-wrf-task.ps1.
$ErrorActionPreference = 'Stop'

Add-Type -Namespace Nevis -Name Power -MemberDefinition @'
[DllImport("kernel32.dll")]
public static extern uint SetThreadExecutionState(uint esFlags);
'@
$ES_CONTINUOUS = [uint32]'0x80000000'
$ES_SYSTEM_REQUIRED = [uint32]'0x00000001'

[void][Nevis.Power]::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED)
try {
    & wsl.exe -d Ubuntu-24.04 -e bash -lc '~/nevis-forecast/scripts/wrf-nightly.sh'
    $code = $LASTEXITCODE
} finally {
    [void][Nevis.Power]::SetThreadExecutionState($ES_CONTINUOUS)
}
exit $code
