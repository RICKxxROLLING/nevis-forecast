# Pause WRF while the PC is wanted for a game or other heavy work, and run it
# at low priority the rest of the time. Runs in the background from logon
# (register with scripts/register-wrf-task.ps1 -Watcher); settings in
# config/wrf-watch.psd1.
#
# Pausing freezes the physics-experiment containers inside WSL
# (scripts/wrf-pause.sh): nothing is lost and the run carries on where it
# stopped. The nightly forecast is never paused, so it is stored in time
# for the 12 UTC day-ahead table; it only runs at low priority. A pause is held
# for 15 min at a time and refreshed while the game is on, so if this
# watcher stops, the run resumes by itself.
#
# Manual switch: scripts/wrf-pause-toggle.ps1 (a "Pause WRF" shortcut on the
# desktop and Start menu after `wrf-pause-toggle.ps1 -Install`) creates or
# deletes %LOCALAPPDATA%\Nevis\pause-wrf. Switched off, WRF resumes at once
# unless a game is still on.
param([string]$Config = (Join-Path $PSScriptRoot '..\config\wrf-watch.psd1'))
$ErrorActionPreference = 'Continue'

$dir = Join-Path $env:LOCALAPPDATA 'Nevis'
New-Item -ItemType Directory -Force -Path $dir | Out-Null
$logFile = Join-Path $dir 'wrf-watch.log'
$manual = Join-Path $dir 'pause-wrf'
$stateFile = Join-Path $dir 'wrf-state.txt'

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
    # wsl.exe now and then fails to start (0xC0000142): report it, so the
    # caller tries again on the next check rather than 5 min later.
    if ($LASTEXITCODE -ne 0) { Log "wrf-pause.sh $arguments failed ($LASTEXITCODE): $out"; return $null }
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
$lastReason = $null
$pausedAt = $null           # last pause call (it is refreshed every 5 min)
$vmPid = $null
$nightlyRunning = $false    # the nightly forecast holds the PC: never paused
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
        $vmPid = $null; $pausedAt = $null; $nightlyRunning = $false
        Set-Content -Path $stateFile -Value 'idle (WSL is not running)'
        Start-Sleep -Seconds $cfg.IntervalSeconds
        continue
    }
    if ($vm.Id -ne $vmPid) { $vmPid = $vm.Id; $pausedAt = $null; $nightlyRunning = $false }

    # Low priority, always (Windows forgets it when WSL restarts).
    if ($cfg.VmPriority -and "$($vm.PriorityClass)" -ne $cfg.VmPriority) {
        try { $vm.PriorityClass = $cfg.VmPriority; Log "WSL VM priority set to $($cfg.VmPriority)" }
        catch { if (-not $priorityWarned) { Log "cannot set the WSL VM priority: $_"; $priorityWarned = $true } }
    }

    $reason = Get-Reason $cfg ([ref]$gpuSince)
    if ($reason) { $lastBusy = $now }
    # Switched off by hand: resume now, not after the quiet time.
    elseif ($lastReason -eq 'manual switch') { $lastBusy = $null }
    $lastReason = $reason
    $busy = $lastBusy -and (($now - $lastBusy).TotalSeconds -lt $cfg.ResumeAfterSeconds)

    if ($busy -and -not $nightlyRunning) {
        if (-not $pausedAt -or ($now - $pausedAt).TotalSeconds -ge 300) {
            $answer = Invoke-Pause $cfg.Distro 'status'
            if ($null -eq $answer) { Start-Sleep -Seconds $cfg.IntervalSeconds; continue }
            $job = ($answer -split '\s+')[0]
            if ($job -eq 'nightly') {
                # The nightly forecast is never paused. A pause left from an
                # experiment just before it is lifted (wrf-pause.sh freezes
                # only experiments, and the nightly runner ignores the flag).
                if ($pausedAt) { [void](Invoke-Pause $cfg.Distro 'resume'); $pausedAt = $null }
                $nightlyRunning = $true
                Log "nightly forecast running: not paused ($reason)"
            } else {
                if ($null -ne (Invoke-Pause $cfg.Distro 'pause 900')) {
                    if (-not $pausedAt) { Log "paused WRF ($job): $reason" }
                    $pausedAt = $now
                }
            }
        }
    } elseif ($pausedAt) {
        if ($null -ne (Invoke-Pause $cfg.Distro 'resume')) {
            Log 'resumed WRF'
            $pausedAt = $null
        }
    }
    if (-not $busy) { $nightlyRunning = $false }
    # For the manual switch to report what is happening.
    $shown = 'running'
    if ($pausedAt) { $shown = "paused ($(if ($reason) { $reason } else { 'resuming soon' }))" }
    elseif ($busy -and $nightlyRunning) { $shown = 'running: the nightly forecast is never paused' }
    Set-Content -Path $stateFile -Value $shown
    Start-Sleep -Seconds $cfg.IntervalSeconds
}
