# Manual switch for the WRF watcher (scripts/wrf-watch.ps1): click once to
# pause WRF, again to let it run. Shows a notification saying which.
#
#   wrf-pause-toggle.ps1           toggle
#   wrf-pause-toggle.ps1 -Status   only say whether WRF is paused
#   wrf-pause-toggle.ps1 -Install  add "Pause WRF" to the desktop and Start menu
#
# A pause by hand holds until you switch it off. It pauses the physics
# experiments only: the nightly forecast is never paused.
param([switch]$Status, [switch]$Install)

$dir = Join-Path $env:LOCALAPPDATA 'Nevis'
New-Item -ItemType Directory -Force -Path $dir | Out-Null
$flag = Join-Path $dir 'pause-wrf'
$stateFile = Join-Path $dir 'wrf-state.txt'

if ($Install) {
    $shell = New-Object -ComObject WScript.Shell
    $places = @([Environment]::GetFolderPath('Desktop'), (Join-Path ([Environment]::GetFolderPath('Programs')) 'Nevis'))
    foreach ($place in $places) {
        New-Item -ItemType Directory -Force -Path $place | Out-Null
        $lnk = $shell.CreateShortcut((Join-Path $place 'Pause WRF.lnk'))
        # Through a headless console, so no window flashes up.
        $lnk.TargetPath = Join-Path $env:WINDIR 'System32\conhost.exe'
        $lnk.Arguments = "--headless powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -File `"$PSCommandPath`""
        $lnk.IconLocation = (Join-Path $env:WINDIR 'System32\imageres.dll') + ',101'
        $lnk.Description = 'Pause or resume the Nevis WRF model runs'
        $lnk.Save()
        Write-Host "added $($lnk.FullName)"
    }
    Write-Host 'Pin it to the taskbar from the Start menu, or give it a shortcut key in its Properties.'
    return
}

function Show-Note([string]$title, [string]$text) {
    try {
        [void][Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime]
        [void][Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime]
        $xml = New-Object Windows.Data.Xml.Dom.XmlDocument
        $esc = { param($t) [Security.SecurityElement]::Escape($t) }
        $xml.LoadXml("<toast><visual><binding template='ToastGeneric'><text>$(& $esc $title)</text><text>$(& $esc $text)</text></binding></visual></toast>")
        # PowerShell's own app id: toasts need a registered app to come from.
        $app = '{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe'
        [Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($app).Show(
            [Windows.UI.Notifications.ToastNotification]::new($xml))
    } catch {
        # Older Windows or toasts blocked: a balloon from the tray instead.
        Add-Type -AssemblyName System.Windows.Forms, System.Drawing
        $icon = New-Object System.Windows.Forms.NotifyIcon
        $icon.Icon = [System.Drawing.SystemIcons]::Information
        $icon.Visible = $true
        $icon.ShowBalloonTip(5000, $title, $text, 'Info')
        Start-Sleep -Seconds 6
        $icon.Dispose()
    }
}

$watcher = Get-ScheduledTask -TaskPath '\Nevis\' -TaskName 'Nevis WRF watcher' -ErrorAction SilentlyContinue
$warn = if (-not $watcher -or $watcher.State -ne 'Running') { ' The watcher is not running, so nothing will happen until it is.' } else { '' }

if ($Status) {
    $now = if (Test-Path $stateFile) { (Get-Content $stateFile -Raw).Trim() } else { 'unknown' }
    $by = if (Test-Path $flag) { ' Paused by hand.' } else { '' }
    Show-Note 'Nevis WRF' "WRF is $now.$by$warn"
} elseif (Test-Path $flag) {
    Remove-Item $flag
    Show-Note 'Nevis WRF resumed' "WRF carries on within 10 seconds (unless a game is still on).$warn"
} else {
    New-Item -ItemType File -Path $flag | Out-Null
    Show-Note 'Nevis WRF paused' "WRF experiments freeze within 10 seconds (the nightly forecast is never paused). Click Pause WRF again to resume.$warn"
}
