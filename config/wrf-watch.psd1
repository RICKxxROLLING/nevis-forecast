# Settings for scripts/wrf-watch.ps1: when to pause WRF on the PC.
# Edit and save; the watcher reads this file again every minute.
@{
    # The WSL distribution that runs WRF.
    Distro = 'Ubuntu-24.04'

    # Windows priority for the WSL VM (VmmemWSL) while WRF runs: 'Idle',
    # 'BelowNormal' or 'Normal'. Below normal: anything you start yourself
    # gets the CPU first, and WRF uses what is left.
    VmPriority = 'BelowNormal'

    # Pause when any of these programs is running (names without .exe, as
    # Task Manager's Details tab shows them). Games are mostly caught by the
    # GPU and full-screen checks below; list heavy work that doesn't use the
    # GPU here (video encoding, renders, compiles).
    Processes = @(
        'HandBrake'
        'blender'
    )

    # Pause when the GPU's 3D engine is above this load (%) for this long.
    # WRF never uses the GPU, so this is a game (or a render) on Windows.
    GpuBusyPercent = 40
    GpuBusySeconds = 20

    # Pause when a full-screen Direct3D game is in front.
    FullScreenGames = $true

    # Resume once none of the above has been true for this long, so a
    # loading screen or alt-tab doesn't thaw it.
    ResumeAfterSeconds = 180

    # Only the physics experiments are paused. The nightly forecast (04:15
    # UTC) never is: it runs at low priority so it is stored before the 12 UTC
    # day-ahead issue time.

    # How often to look (seconds).
    IntervalSeconds = 10
}
