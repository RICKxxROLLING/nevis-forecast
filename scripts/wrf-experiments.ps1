# PEAK physics screen: Windows Task Scheduler entry point. Keeps the PC
# awake while WSL runs scripts/wrf-experiments.sh. Register with
# scripts/register-wrf-task.ps1 -Experiments.
$ErrorActionPreference = 'Stop'
Add-Type -Namespace Nevis -Name Power2 -MemberDefinition @'
[DllImport("kernel32.dll")]
public static extern uint SetThreadExecutionState(uint esFlags);
'@
$ES_CONTINUOUS = [uint32]'0x80000000'
$ES_SYSTEM_REQUIRED = [uint32]'0x00000001'
[void][Nevis.Power2]::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED)
try {
    & wsl.exe -d Ubuntu-24.04 -e bash -lc '~/nevis-forecast/scripts/wrf-experiments.sh'
    $code = $LASTEXITCODE
} finally {
    [void][Nevis.Power2]::SetThreadExecutionState($ES_CONTINUOUS)
}
exit $code
