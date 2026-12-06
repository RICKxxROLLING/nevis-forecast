# Pause WRF while the PC is wanted for a game or other heavy work, and run it
# at low priority the rest of the time. Runs in the background from logon
# (register with scripts/register-wrf-task.ps1 -Watcher); settings in
# config/wrf-watch.psd1.
#
# Pausing freezes the WRF containers inside WSL (scripts/wrf-pause.sh):
# nothing is lost and the run carries on where it stopped. A pause is held
# for 15 min at a time and refreshed while the game is on, so if this
# watcher stops, the run resumes by itself.
#
# Manual switch: create %LOCALAPPDATA%\Nevis\pause-wrf to pause, delete it to
# resume (scripts/wrf-pause-toggle.ps1 does that).
param([string]$Config = (Join-Path $PSScriptRoot '..\config\wrf-watch.psd1'))
$ErrorActionPreference = 'Continue'

$dir = Join-Path $env:LOCALAPPDATA 'Nevis'
New-Item -ItemType Directory -Force -Path $dir | Out-Null
$logFile = Join-Path $dir 'wrf-watch.log'
$manual = Join-Path $dir 'pause-wrf'

function Log([string]$msg) {
    if ((Test-Path $logFile) -and (Get-Item $logFile).Length -gt 1MB) {
        Move-Item -Force $logFile "$logFile.1"
    }
    Add-Content -Path $logFile -Value ("{0:yyyy-MM-dd HH:mm:ss} {1}" -f (Get-Date), $msg)
}

Add-Type -Namespace Nevis -Name Shell -MemberDefinition @'
[DllImport("shell32.dll")]
public static extern int SHQueryUserNotificationState(out int state);
'@
$QUNS_RUNNING_D3D_FULL_SCREEN = 3

function Read-Settings {
    try { return Import-PowerShellDataFile -Path $Config } catch { Log "cannot read $Config : $_"; return $null }
}

function Get-Vm { Get-Process -Name 'VmmemWSL', 'vmmem' -ErrorAction SilentlyContinue | Select-Object -First 1 }

function Invoke-Pause([string]$distro, [string]$arguments) {
    $out = & wsl.exe -d $distro -e bash -lc "~/nevis-forecast/scripts/wrf-pause.sh $arguments" 2>&1
    if ($LASTEXITCODE -ne 0) { Log "wrf-pause.sh $arguments failed ($LASTEXITCODE): $out" }
    return "$out".Trim()
}

function Get-GpuLoad {
    # The busiest 3D engine, summed over the processes using it.
    try {
        $samples = (Get-Counter '\GPU Engine(*engtype_3D)\Utilization Percentage' -ErrorAction Stop).CounterSamples
    } catch { return 0 }
    $byEngine = @{}
    foreach ($s in $samples) {
        $key = if ($s.InstanceName -match '(luid_\w+?_phys_\d+_eng_\d+)') { $Matches[1] } else { 'all' }
        $byEngine[$key] = [double]$byEngine[$key] + $s.CookedValue
    }
    if ($byEngine.Count -eq 0) { return 0 }
    return ($byEngine.Values | Measure-Object -Maximum).Maximum
}

function Get-Reason($cfg, [ref]$gpuSince) {
    if (Test-Path $manual) { return 'manual switch' }
    foreach ($name in @($cfg.Processes)) {
        if ($name -and (Get-Process -Name $name -ErrorAction SilentlyContinue)) { return "$name is running" }
    }
    if ($cfg.FullScreenGames) {
        $state = 0
        if ([Nevis.Shell]::SHQueryUserNotificationState([ref]$state) -eq 0 -and $state -eq $QUNS_RUNNING_D3D_FULL_SCREEN) {
            return 'full-screen game'
        }
    }
    $gpu = Get-GpuLoad
    if ($gpu -ge $cfg.GpuBusyPercent) {
        if (-not $gpuSince.Value) { $gpuSince.Value = Get-Date }
        if (((Get-Date) - $gpuSince.Value).TotalSeconds -ge $cfg.GpuBusySeconds) { return ("GPU {0:N0}%" -f $gpu) }
    } else {
        $gpuSince.Value = $null
    }
    return $null
}

$cfg = Read-Settings
if (-not $cfg) { exit 1 }
Log "watcher started ($Config)"
$cfgReadAt = Get-Date
$gpuSince = $null
$lastBusy = $null           # when a reason to pause was last seen
$pausedAt = $null           # last pause call (it is refreshed every 5 min)
$vmPid = $null
$nightlyExempt = $false     # this nightly run has been paused long enough
$priorityWarned = $false

$vm = Get-Vm
if ($vm) { [void](Invoke-Pause $cfg.Distro 'resume') }   # a pause left from before

while ($true) {
    if (((Get-Date) - $cfgReadAt).TotalSeconds -ge 60) {
        $new = Read-Settings
        if ($new) { $cfg = $new }
        $cfgReadAt = Get-Date
    }
    $now = Get-Date
    $vm = Get-Vm
    if (-not $vm) {
        # WSL isn't running, so neither is WRF; never start it from here.
        $vmPid = $null; $pausedAt = $null; $nightlyExempt = $false
        Start-Sleep -Seconds $cfg.IntervalSeconds
        continue
    }
    if ($vm.Id -ne $vmPid) { $vmPid = $vm.Id; $pausedAt = $null; $nightlyExempt = $false }

    # Low priority, always (Windows forgets it when WSL restarts).
    if ($cfg.VmPriority -and "$($vm.PriorityClass)" -ne $cfg.VmPriority) {
        try { $vm.PriorityClass = $cfg.VmPriority; Log "WSL VM priority set to $($cfg.VmPriority)" }
        catch { if (-not $priorityWarned) { Log "cannot set the WSL VM priority: $_"; $priorityWarned = $true } }
    }

    $reason = Get-Reason $cfg ([ref]$gpuSince)
    if ($reason) { $lastBusy = $now }
    $busy = $lastBusy -and (($now - $lastBusy).TotalSeconds -lt $cfg.ResumeAfterSeconds)

    if ($busy -and -not $nightlyExempt) {
        if (-not $pausedAt -or ($now - $pausedAt).TotalSeconds -ge 300) {
            $status = (Invoke-Pause $cfg.Distro 'status') -split '\s+'
            $job, $state, $held = $status[0], $status[1], [int]$status[2]
            if ($job -eq 'nightly' -and $state -eq 'paused' -and $held -ge 60 * $cfg.NightlyMaxPauseMinutes) {
                [void](Invoke-Pause $cfg.Distro 'resume')
                $nightlyExempt = $true; $pausedAt = $null
                Log "nightly run paused $([int]($held / 60)) min: resumed at low priority so it is stored in time"
            } elseif ($job -eq 'nightly' -and $cfg.NightlyMaxPauseMinutes -le 0) {
                $nightlyExempt = $true
            } else {
                [void](Invoke-Pause $cfg.Distro 'pause 900')
                if (-not $pausedAt) { Log "paused WRF ($job, $state): $reason" }
                $pausedAt = $now
            }
        }
    } elseif ($pausedAt) {
        [void](Invoke-Pause $cfg.Distro 'resume')
        Log 'resumed WRF'
        $pausedAt = $null
    }
    if (-not $busy) { $nightlyExempt = $false }
    Start-Sleep -Seconds $cfg.IntervalSeconds
}
