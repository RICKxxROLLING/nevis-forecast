# Phase 3 trial: WRF 9 / 3 / 1 km on the personal PC

On the page and in the reports the model is called **PEAK** (Precipitation
Estimates At 1 Km, after Nevis Peak). In the database it stays model
`wrf_1km`, provider `wrf-home`.

**Status (2026-11-23): in development on the PC (WSL2 Ubuntu 24.04 +
Docker). Not deployed, not scheduled, not scored.** Development started ahead of the PLAN §7 gate by the owner's
choice; the gate still decides whether it is ever *used*: it needs ~6 months
of Phase 0–2 scores and a gap that 1 km could plausibly fill (the AROME-
Antilles rows in the verification reports are the evidence to watch).

## What it is

| | |
|---|---|
| Machine | personal PC at Beach: Ryzen 7 3800X (8 cores / 16 threads), 32 GB, Windows 11 |
| Runtime | WSL2 Ubuntu + Docker; WRF 4.6.1 / WPS 4.6.0 image built from `docker/wrf/Dockerfile` |
| Domains | 9 km (1080 × 900 km) → 3 km (450 km) → 1 km (120 × 90 km over St Kitts, Nevis and the sea upwind); Mercator; one-way nests |
| Physics | Thompson, MYNN 2.5, RRTMG, Noah; Kain–Fritsch on 9 km only |
| Boundaries | GFS 0.25°, 00 UTC cycle, every 3 h, cut to the domain by the NOMADS filter (AWS bucket as fallback) |
| Output | hourly house-point forecast → Unraid TimescaleDB as provider `wrf-home`, model `wrf_1km` |

Code: `packages/wrf/` (`nevis wrf …`), settings `config/wrf.yaml`, tests
`tests/test_wrf.py`. The house position is read from `NEVIS_LATITUDE` /
`NEVIS_LONGITUDE` on the PC, never from the repo; domain centres are public
points.

`nevis wrf plan` prints the layout. Measured on the 3800X (8 MPI ranks): a
48 h run takes **6.4 h** (22 900 s, 27 % of the 24 h limit), so the 54 h lead used
since 2026-11-24 takes ~7.2 h (limit 27 h); of the model
time the 1 km domain takes ~42 %, the 3 km ~40 %, the 9 km ~11 %.

## Disk: about 50 GB, flat

| | Size | |
|---|---|---|
| WPS static geography | ~29 GB | once (delete the 2.6 GB tarball after unpacking) |
| WRF image | 2.3 GB | once (Docker's own disk) |
| Thompson tables + static | 0.4 GB | once, cached in `static/` |
| One run while it runs | ~5.8 GB | 9 km and 3 km saved every 3 h, 1 km hourly |
| One run after a good finish | 2.3 GB | 49 hourly 1 km files (48 MB each), logs, namelists; 3.5 GB pruned |
| Database, per run | ~10–20 KB | |

Every run clears old run folders before it starts and again when it ends
(failed ones too): at most `keep_runs` (7) folders including the current
one, and fewer if they pass `max_runs_gb` (15 GB). The oldest go first. So
the work dir stays at about 29.5 GB of setup + 15 GB of runs (6 runs at
2.3 GB) ≈ 45 GB, plus ~3.5 GB more while a run is in progress. Measured
after the first full run: 32 GB. The log records `pruned_mb` and
`removed_runs` for each cycle.

## Kill criteria (PLAN §7, unchanged)

- A cycle must finish in under half its lead in compute: 27 h for 54 h (`run_log.json` records
  `within_limit`).
- After 3 months of scoring it must beat the Phase 2 MOS on 24 h rain.
- It must not get in the way of the PC's normal use (runs overnight).

## Setting up the PC (owner's steps — they change Windows)

1. **WSL2 + Ubuntu** (admin PowerShell, then reboot):
   `wsl --install -d Ubuntu-24.04`
2. **Give WSL the cores and memory.** In `%UserProfile%\.wslconfig`:
   ```
   [wsl2]
   processors=16
   memory=24GB
   ```
3. **Docker inside WSL.** Either Docker Desktop with WSL integration on, or
   Docker Engine in Ubuntu (`sudo apt install docker.io`, add yourself to the
   `docker` group).
4. **Work inside the Linux file system**, not `/mnt/c` or `/mnt/d`: WPS
   writes file names with colons, which Windows drives refuse, and I/O is
   much faster there. In Ubuntu:
   ```
   git clone https://github.com/RICKxxROLLING/nevis-forecast ~/nevis-forecast
   cd ~/nevis-forecast && python3 -m venv .venv && .venv/bin/pip install -e .
   ```
5. **Build the WRF image** (30–60 min; the Dockerfile is a draft and will
   likely need a fix or two on the first build):
   `docker build -t nevis-wrf:4.6 docker/wrf`
6. **Static geography** (~2.6 GB download, ~29 GB unpacked) into
   `~/nevis-wrf/WPS_GEOG`: the "mandatory high-resolution" set from the WRF
   site (`geog_high_res_mandatory.tar.gz`).
7. **Environment** in `~/nevis-forecast/.env` (never committed, mode 600):
   `NEVIS_LATITUDE`, `NEVIS_LONGITUDE` and `NEVIS_DSN`
   (`postgresql://nevis:…@10.2.1.75:5432/nevis`), copied from the Unraid
   stack's `.env`.
8. **Database on the LAN.** The stack's `.env` on Unraid sets
   `NEVIS_DB_BIND=10.2.1.75`, so the compose file publishes TimescaleDB on
   the LAN address only (without it, loopback only). Nothing is forwarded on
   the router.
9. **Nightly task.** In Windows PowerShell (no admin needed):
   `scripts\register-wrf-task.ps1`. It registers `\Nevis\Nevis WRF nightly`
   at 04:00 UTC (23:00 at Beach in winter, 00:00 in summer), running `scripts/wrf-nightly.ps1`, which keeps
   the PC awake and runs `scripts/wrf-nightly.sh` in WSL. It runs only while
   you are signed in (so no password is stored); it starts late if the PC
   was off then, and wakes the PC from sleep only if wake timers are
   allowed in the power plan. Logs: `~/nevis-wrf/logs/<cycle>.log`.

   **Left unattended.** The PC's power plan never sleeps or hibernates on
   mains and allows wake timers (checked 2026-11-24), so it is ready every
   night. The one gap is a restart (Windows Update, a power cut): the task
   needs you signed in. Windows Update restarts are covered by Settings →
   Accounts → Sign-in options → "Use my sign-in info to automatically finish
   setting up after an update"; a power cut is not, unless Windows signs in
   automatically. Running the task while signed out ("S4U") needs an admin
   PowerShell to register and has not been tested with WSL.

## The nightly run

`scripts/wrf-nightly.sh` picks the newest 00 UTC cycle (the day before's
before 03:30 UTC), pulls `main`, loads `.env`, and runs every step through
`store`. It skips a cycle that is already stored, and it never runs twice
at once. With C physics it stored at 11:42–12:23 UTC from a 04:15 start (19–23 Dec); see "C pinned" for the earlier start. That is close to the 12 UTC issue time the day-ahead table scores; a run finishing after 12 UTC drops that day from the table (the previous run is too short to cover it). Each night stores a
`forecast_run` (`wrf-home` / `wrf_1km`, the house point) and a `wrf_field`
row (the map). The page (an image from 2026-11-24 or later) shows the map
card once the first row exists; the card says "stale" after 36 h without
a new run.

**Lead: 54 h.** The 00 UTC run then covers all of tomorrow in local time (to
04 UTC the day after), so it has a full day total in the page's daily model
comparison. That comparison shows it as an outlined bar, "Our 1 km (trial)",
outside the median and range; the day-ahead table ("Which models do best
here?") scores it beside the others, one case a day issued at 12 UTC, which
needs the run stored before then.

**Lagged ensemble (free).** Each run overlaps the next night's run for its
last 30 h, so every hour of the newest run's first 30 h is forecast twice. `/api/wrf` sends `lagged`: per hour, how many of the runs that cover
it (outside their 6 h spin-up) have ≥ 0.2 mm within 2 km of each square,
and each earlier run's amount at the house. The page has a "Runs agreeing"
map and draws the night before's run on the house chart. With 54 h runs
there are two members for +7 to +30 h (the run two nights back reaches only
+6, inside the newest run's spin-up); a 72 h lead would give three on day one
and two on day two, at ~9.6 h of compute a night.

**Synthetic radar terrain (live 2026-11-24).** The nowcast's warm-shower
layers multiply the models' shower chance by a terrain factor per point and
radar square. That factor is now the geometric mean of the slope formula
(`nowcast/terrain.py`) and the 1 km pattern (`nowcast/wrf_pattern.py`): the
mean rain of the runs of the last 3 days past spin-up, smoothed ~1.5 km,
against the open sea around. A few hours of one run were tried first and
rejected: on the first run the house swung from x0.4 to x2.5 hour to hour,
uncorrelated with the terrain. `terrain.wrf_weight` (0.5) moves it toward
the 1 km pattern once the scores say so; layer runs record `oro-v1+wrf`.
First live cycle: house x1.48 (1 km x1.33, formula x1.65).

## Sharing the PC: low priority, and a pause for games (2026-12-06)

WRF uses all 8 cores for hours, on the PC that is also used for games. So:

- **Always low priority.** Every step runs under `nice` (`run.nice`, 10) in
  WSL, and the watcher sets the WSL VM (`VmmemWSL`) to *below normal* on the
  Windows side, so programs started by hand get the CPU first.
- **Paused while a game or heavy program runs.** `scripts/wrf-watch.ps1`
  runs from logon (`scripts/register-wrf-task.ps1 -Watcher`) and checks every
  10 s for: a full-screen Direct3D game, the GPU's 3D engine above 40 % for
  20 s (WRF never uses the GPU), a program listed in `config/wrf-watch.psd1`,
  or the manual switch. It then calls
  `scripts/wrf-pause.sh pause`, which freezes the experiment containers
  (`docker pause`: nothing is lost) and sets `~/nevis-wrf/paused`, so the
  experiment runner starts no new step. Three quiet minutes later it resumes.
- **The nightly forecast is never paused** (from 2026-12-07), by a game or
  by hand: only the physics experiments are. The nightly run stores PEAK at
  ~11:00 UTC, about an hour before the 12 UTC day-ahead issue time that the
  gate table scores; a 2 h pause would drop that day. It still runs at low
  priority.
- **Manual switch.** `scripts/wrf-pause-toggle.ps1 -Install` adds a
  "Pause WRF" shortcut to the desktop and Start menu: one click pauses, the
  next resumes at once, each with a notification (`-Status` only reports).
  A pause by hand holds until switched off (experiments only).
- **A pause runs out.** The flag holds for 15 min and the watcher renews it
  every 5; if the watcher dies or the PC sleeps, the runner lifts it itself.
- **Paused time is not compute time.** Pauses are logged to
  `~/nevis-wrf/logs/pauses.tsv`; each step records its `paused_seconds`, and
  the kill criterion counts only the rest. A paused experiment shows as
  `paused`, not `stalled`.
- **The cutoffs.** An experiment only starts if it should finish by 03:30
  UTC, but a pause can push it past that. It stops itself at 03:55; if one
  still holds the lock, the nightly run (04:00) stops it after a minute (`wrf-pause.sh stop-experiments`): it
  is marked `interrupted` and runs again another day. The nightly run itself
  is never paused, so it is stored before the 12 UTC scoring.
- A paused run keeps its memory (WSL may use up to 24 GB, `.wslconfig`); only the CPU is freed.
- Logs: `%LOCALAPPDATA%\Nevis\wrf-watch.log` on Windows,
  `~/nevis-wrf/logs/pause.log` in WSL.

## Guadeloupe 1 km (verification only, from 2026-12-01)

A second 1 km grid over Guadeloupe (121 × 90 km: Basse-Terre, Grande-Terre,
Marie-Galante, La Désirade and ~25 km of sea upwind; 15.81–16.62 °N,
61.89–60.76 °W) runs **after** the forecast is stored, so Nevis's scoring
never waits for it.

- **How:** WRF's `ndown`. The main run's 3 km output, now saved hourly instead
  of every 3 h, gives the boundaries. metgrid and real.exe on the layout
  9 → 3 → Guadeloupe give its 1 km initial state. ndown.exe makes the initial
  and boundary files, then wrf.exe runs it alone. It works in
  `runs/<cycle>/ds_guadeloupe-1km/`, and pruning waits until it's done.
- **Why Guadeloupe:** tall terrain (La Soufrière, 1467 m) right beside the
  Le Moule radar (quality 90+) and Météo-France gauges. It tests whether the
  1 km model gets rain over high ground right, which the Nevis gauges are too
  few to show.
- **Cost:** measured 2026-11-30 on a 3 h test: its wrf.exe took 578 s
  against 1330 s for the whole 9/3/1 km main run. That's ~2.9 h for 54 h, so
  it's done around 14:00 UTC. ndown and its setup take under 20 s. It isn't
  counted in the kill criterion.
- **Stored:** hourly rain, terrain and land on a 0.01° grid, one row per
  cycle in `wrf_verify_field` (model `wrf_1km_gp`). Not on the page, not
  scored as a forecast. A failure is logged in `run_log.json` →
  `downscale` and never fails the run.
- **Not built yet:** scoring it against the archived radar (`/data/mfradar`)
  and Guadeloupe's gauges.

## Why PEAK is dry (investigated 2026-12-04)

After 10 days PEAK forecast only 44 % of the gauge's day-ahead rain, while
its own parent GFS forecast 142 %. Measured on the stored maps:

- **The first 6 h are almost rainless.** Over Guadeloupe the model averaged
  0.01 mm/h against the radar's 0.15. That's the cold start: GFS gives no
  cloud or rain to start from. The scores already skip it.
- **The 1 km grid is drier than its own 3 km parent.** Over Guadeloupe's sea
  the 1 km rain is 0.4–0.7 of the radar, the 3 km 0.6–0.97. Suspect: MYNN's
  shallow-cloud mass flux (EDMF), whose non-raining subgrid clouds take
  moisture from the showers the grid would resolve.
- **The 3 km parent is a little dry too.** It has no cumulus scheme, and
  trade-wind showers (~1 km across) are too small to resolve at 3 km.
- **The edge matters only a little.** Within ~13 km of the 1 km grid's east
  edge the ratio is 0.42; further in, ~0.7.
- **High ground is fine.** Above 1000 m the model rains 1.45 times the radar.

**The screen** (`config/wrf_experiments.yaml`) re-runs 1 and 2 Dec for 24 h
with one change each:
- A: EDMF off on the 1 km grid;
- B: Grell–Freitas cumulus on the 9 and 3 km grids (WRF needs one cumulus
  scheme on every grid that uses one, so KF on 9 km with GF on 3 km is
  refused by real.exe);
- C: Thompson aerosol-aware, with UCAR's monthly aerosol climatology
  (`QNWFA_QNIFA_SIGMA_MONTHLY.dat` in the WPS geography folder, fed to
  metgrid as `constants_name`; `wif_input_opt = 1`);
- D: 60 vertical levels.

It runs by day on the PC (`scripts/wrf-experiments.sh`, task "Nevis WRF
experiments", 14:15 UTC) in `~/nevis-wrf/experiments/<name>`. It shares the
nightly run's lock and starts a run only if it should finish by 03:30 UTC.
The nightly run now waits up to 2 h for that lock instead of skipping a night.

Its maps are stored as `exp:<name>:<model>` in `wrf_verify_field`. The
hourly scoring job compares them with the nightly maps for the same hours:
Guadeloupe against the radar, Nevis against the gauges. The results are in
"Physics tests" on /1km. `nevis wrf experiments` lists their status.

**Promotion.** Before each nightly run, `wrf/promote.py` reads the screen's
scores from /api/onekm and adopts the best experiment that has been scored
on every screen night, beats the nightly's Guadeloupe 1 km skill (mean FSS
at 11 and 21 km) by 0.02, keeps its rain within 0.6–1.5 of the radar and at
least 80 % of the nightly's rain at the Nevis gauges, and costs no more than
1.15× the expected hours (thresholds under `promote:` in config/wrf.yaml).
The choice is kept in `~/nevis-wrf/promotion.json` (the last one stands if
the site is down), each change is a line in `~/nevis-wrf/promotions.log`,
and every stored map says which physics made it. An adopted experiment that
fails a nightly run is never adopted again, and if it failed within 30 min
the night is re-run with config/wrf.yaml. `--no-promote` skips it.

The nightly run also keeps its GFS boundary files in
`~/nevis-wrf/gfs-archive` (120 days, ~60 MB a night), so any past night can
be re-run.

## Too wet after the switch (checked 2026-12-15)

The auto-pick put B on the nightly from the 9 Dec run and H from 12 Dec.
Day-ahead at the house gauge (12 UTC issue), 5–14 Dec: gauge 15.8 mm,
PEAK 69.0 mm (12.2 on dry 9 Dec under B, 27.9 on 13 Dec under H against
1.3), Météo-France 11.1, ECMWF 15.2. The gate's bias ratio for PEAK went from
0.44 (4 Dec) to 2.4. On the wet 4–6 Dec side nights H made 2.89x the radar
over Guadeloupe (control 0.49) and 2.03x the Nevis gauges: B's
Grell–Freitas is the likely cause (B alone 0.98, H 1.33 on 1–2 Dec).

- The 15 Dec run fell back to config/wrf.yaml by accident: the image could
  not find wrf_experiments.yaml (installed under site-packages), so the
  side nights sat in the control row and no experiment's hours matched it.
  Fixed in #25.
- The auto-pick now also checks a side test with exactly the same physics
  (same keys bar `about`, `cycles`, `hours`, `needs`): once scored, its rain
  over the radar must also be within 0.6–1.5. That blocks H (2.89). It
  picks B for the 16 Dec run (Riley's call, 2026-12-15).
- B_wet_nights (B on 4–6 Dec) runs first, so a too-wet B is dropped by the
  same rule; then C_wet_nights (C alone), the likely next physics; then
  the rest of J_wet_nights.
- C is held back by the gauge rule (7.3 mm at the Nevis gauges on 1–2 Dec
  against the nightly's 12.5); that rests on 9 wet hours, none caught by
  any test.

## C pinned (2026-12-23)

The nightly runs C (aerosol-aware Thompson on GFS), set by `promote: pin:` in
config/wrf.yaml, and the scores no longer change it.

| 4–6 Dec, Guadeloupe 1 km | rain ÷ radar | skill (mean FSS 11/21 km) | Nevis gauges, 66 mm |
|---|---|---|---|
| Old nightly | 0.49 | 0.23 | 39 mm |
| **C** | **0.64** | **0.27** | **44 mm** |
| B | 2.43 | 0.29 | 126 mm |
| H (B + C) | 2.89 | 0.29 | 131 mm |

- The auto-pick had already moved the nightly to C on 19 Dec, once B and H
  were ruled out as too wet and C passed the gauge rule on the rescored
  gauges (21.0 of the old nightly's 24.2 mm, 87 %).
- It would not have stayed: the auto-pick changed the physics six times from
  9 to 19 Dec, and it needs the 1–2 Dec nights, which leave the 45-day
  scoring window in mid-January. With no control scores it goes back to
  config/wrf.yaml.
- `physics:` in config/wrf.yaml stays the old setup: the experiments are
  each one change from it, and it is the fallback for a night on which C
  fails in its first 30 minutes. C is then tried again the next night.
- **C is slower, and close to the 12 UTC day-ahead cutoff.** Stored at 11:42,
  11:52, 11:50, 12:23 and 11:50 UTC on 19–23 Dec; the old setup normally at
  10:40–11:08. 22 Dec missed it: the GFS download took 37 min instead of 7.
  A missed night is still a forecast on the page, but not a day-ahead case.
- **Earlier start (Riley's call, 2026-12-23).** The nightly starts at 04:00
  UTC instead of 04:15. On 20–23 Dec the last GFS file reached AWS between
  03:46 and 04:02, so the download now waits for a file that isn't out yet.
  It also fetches three at a time and drops a request after 90 s: files
  normally take ~20 s, but single ones crawled for 7–25 min on 20 and 22 Dec
  without ever failing. Expected: stored ~20 min earlier on a normal night,
  more on a slow one. The experiments' cutoffs moved with it (03:30, 03:55).
- Use stored times for this, not `compute_seconds`, which read up to 25 min
  short of the wall clock on these nights.

## Terrain on the 1 km grid (investigated 2026-12-07)

The 1 km grid has Nevis at 597 m and St Kitts at 781 m (real 985 and
1156 m). Rebuilt offline from Copernicus GLO-90 (3″) on the exact grids,
which reproduces geogrid to within ~10 m (592 / 789 m), the shortfall splits
like this:

| Nevis Peak / Mt Liamuiga / La Soufrière (Guadeloupe 1 km) | m |
|---|---|
| Nightly: GMTED 30″ interpolated, 1 smoothing pass | 597 / 781 / ~1220 |
| GMTED 30″, no smoothing | 636 / ~840 / ~1245 |
| GLO-90 averaged into each 1 km cell, smoothed | ~625 / ~800 / ~1255 |
| GLO-90 cell average, no smoothing (E_fine_terrain) | ~700 / ~855 / ~1265 |
| GLO-90 at the cell centre only (not a cell's height) | ~810 / ~1010 / ~1370 |

So the source data is not wrong: a 1 km cell's true mean height on that
cone is only ~700 m, and smoothing takes ~75 m more. Nothing short of a
finer grid gets close to 985 m; point sampling would raise the summit at the
price of a grid that is higher than the real island on average. The 3 km
grid is lower still (Nevis 372 m; ~490 m unsmoothed). Slopes stay under 20°
in every variant, so neither the time step nor the levels need to change.

It is probably not the main cause of the dry bias: Guadeloupe's 1 km grid
is short of La Soufrière by a similar ~250 m yet over-rains its high
ground (1.45 × radar), and the deficit is largest over the sea. Still worth
one experiment, `E_fine_terrain`, after the physics screen: Copernicus GLO-90
on the 1 km grids and no height smoothing. Set up on the PC with
`nevis wrf terrain --geogrid` (downloads ~2.5 MB of tiles, writes
`topo_cop90/` and `tbl_cop90/GEOGRID.TBL` into the WPS geography folder, runs
geogrid alone in `~/nevis-wrf/terrain-check` and prints the peaks); until
those files exist the experiment waits instead of failing.

## Soil moisture on the islands (investigated 2026-12-07)

GFS's 0.25° land mask has no land at St Kitts or Nevis: in 16–18 N,
63.5–61.5 W its only land cells are Antigua (17.0 N, 61.75 W) and two on
Guadeloupe (checked in the 6 Dec 00 UTC f000 file). On the 1 km grid
metgrid therefore finds no source land at all (LANDSEA 0 everywhere on
met_em.d03) and its `search` option fills all 362 land cells from the one
nearest source cell. Every nightly run so far starts both islands with one
soil moisture per layer, and the 3 km grid's island cells the same:

| Night (00 UTC) | 0–10 | 10–40 | 40–100 | 100–200 cm |
|---|---|---|---|---|
| 4 Dec | 0.236 | 0.228 | 0.186 | 0.330 |
| 5 Dec | 0.276 | 0.242 | 0.190 | 0.330 |
| 6 Dec | 0.263 | 0.201 | 0.174 | 0.330 |
| 7 Dec | 0.242 | 0.191 | 0.171 | 0.330 |

(m³/m³, read from each run's first wrfout_d03.) The islands' soil types on
the 1 km grid are silty clay loam (203 cells) and clay loam (159), with a
wilting point of 0.10–0.12 and field capacity 0.38–0.39 in Noah's table. The
root layers (10–100 cm) thus start a quarter of the way from wilting to
field capacity, and Noah cuts transpiration in proportion, after a wet
season, on forested hills. They hardly change during a run (7 Dec: 0.19 →
0.19 at 10–40 cm after 54 h), so the dry start lasts the whole forecast.
Soil temperature does vary (it is filled per cell). ARPEGE runs take the
same GFS soil.

How much of PEAK's dryness this explains is open. Less evaporation from
~360 km² of island cuts the moisture the hills lift, but drier ground also
heats more, which can strengthen daytime island showers, and the 1 km grid
is also dry over Guadeloupe's open sea, where soil plays no part. Hence an
experiment before any change to the nightly run: `G_wet_soil`
(config/wrf_experiments.yaml) starts every land cell on the 3 km and 1 km
grids at its own soil type's field capacity (`soil: {moisture: fraction}`,
packages/wrf/soil.py, applied to the wrfinput files after real.exe). It is
the upper bound: if rain barely moves, soil is not the cause. If it does,
the nightly needs a real source, in order of effort: a fixed fraction from
season (wet/dry), cycling the soil from the previous night's +24 h 1 km
output (only safe once the rain bias is fixed, else a dry model dries its
own soil), or ERA5-Land (0.1°, ~5 days late) as a slowly updated anomaly.

## Milestones

1. Image builds; `geogrid.exe`, `ungrib.exe`, `metgrid.exe`, `real.exe`,
   `wrf.exe` all present. **Done 2026-11-23**: first build, ~2.3 GB image,
   WRF option 34 (GNU dmpar), Open MPI 4.1.6.
2. `nevis wrf run --steps geogrid`: check the 1 km terrain. **Done
   2026-11-23** (7 s). Nevis comes out as 98 land cells (real area ~93 km²)
   with a highest cell of 597 m; St Kitts 206 cells, 781 m (real peaks 985 m
   and 1156 m). The 3 km grid has 372 / 515 m, the 9 km grid almost no land.
   The 1 km peaks are low because the 30″ (~1 km) source terrain is averaged
   into 1 km cells and Nevis Peak is a narrow cone; turning off WPS's
   terrain smoothing only lifts Nevis to 636 m, so the standard smoothing
   stays (it helps stability on steep slopes). Better terrain would need a
   finer source dataset or a finer grid.
3. Benchmark: `nevis wrf run --lead 6`. **Done 2026-11-23**: 2 898 s for
   6 h on the 23 Nov 00 UTC GFS, projecting ~6.4 h for 48 h. No CFL
   warnings. The model is dry for the first ~4 h (spin-up), so the page
   hides the first 6 h.
4. A full 48 h run. **Done 2026-11-24** on the 24 Nov 00 UTC GFS: fetch
   5 min, `wrf.exe` 6.3 h, 6.4 h in all, no CFL warnings, 2.3 GB kept
   after pruning. Island-wide mean 4.2 mm over land and 1.9 mm over sea; the
   wettest hour in any cell was 11.5 mm. At the house it gives 1.9 mm over
   48 h; the same morning's other models give 0.2 (UKMO) to 3.0 mm
   (Météo-France), with AROME 1.2, ECMWF 1.5, GFS and ICON 2.1. That is a
   plausible run, not yet a score. The map card on the page (`/api/wrf`,
   "Our own 1 km model", shown only once data exists) was checked with this
   run's `fields.npz` through `NEVIS_DEMO_WRF`.
5. Nightly run that stores into the database as `wrf_1km`. **Set up
   2026-11-24**: database published on the LAN, the 24 Nov run stored by
   hand, and the Windows task registered. Not in the scores yet.
6. Add `wrf_1km` to the verification reports and run three months against
   the kill criteria.

## Choosing the parent model (later)

WRF takes its start and edges from a global model, now GFS 00 UTC. Plan
(decided 2026-11-24): keep GFS until `wrf_1km` has about a month of scores,
then try one other parent for a block of weeks and compare. Pick from the
"Which models do best here?" table as it stands then (24 h totals, rain day
= 1 mm). Do not switch nightly to whichever leads: the scores would mix
setups and say nothing.

What WRF needs from a parent: wind, temperature, humidity and height on
pressure levels; surface pressure, 2 m temperature and humidity, 10 m wind,
skin/sea temperature, land mask and ground height; and soil temperature and
moisture on layers. All in GRIB that ungrib reads, with a Vtable.

The timing limit: the run must be stored before 12 UTC (day-ahead scoring),
and 54 h takes ~7.2 h plus ~30 min of preparation, so the parent's data must
be online by ~04:00 UTC. A parent whose 00 UTC run is published later can
use its previous 18 UTC run instead (6 h older; lead 60 h to still cover
tomorrow, ~8 h of computing).

| Parent | Score so far (12 days: miss / CSI ≥ 1 mm) | Free data | Format and grid | Soil fields | WRF support | Work to use it | Notes |
|---|---|---|---|---|---|---|---|
| **GFS** (now) | 2.27 mm / 0.33 | NOMADS, AWS | GRIB2, 0.25°, 30+ levels | Yes | Standard (`Vtable.GFS`) | none | 00 UTC online ~03:30 UTC |
| **ECMWF IFS** | 2.03 / 0.57 | ECMWF open data (keeps only ~4 days) | GRIB2, 0.25°, 13 pressure levels | Yes, but as one variable on 4 layers | ECMWF's patched `rd_grib2.F` and `Vtable.ECMWF_GRIB2_opendata` (a separate ungrib.exe); reported to match the full IFS data on all soil levels | 1–2 days: fetcher, rebuild ungrib with the patch in the Docker image, Vtable | Easiest second parent. Check when 00 UTC is online; may need 18 UTC |
| **Météo-France ARPEGE** | 0.98 / 0.60 | Météo-France's public object store (as AROME), no key | GRIB2 0.25° global, CCSDS-packed; packets by lead (000–024, 025–048, 049–072, 073–102 h); IP1 = T, RH, u, v, geopotential on 34 levels 1–1000 hPa, 3-hourly | Only soil water on 2 layers in local codes (2/3/192, 193, 254, kg m⁻²), no deep soil temperature: soil from GFS | **Built 2026-12-07** (`parent: arpege`, see below) | done; needs a first run on the PC | Best so far. 00 UTC packets online 03:15–03:55 UTC |
| **ICON** | 1.23 / 0.50 | DWD open data, no key | GRIB2 on ICON's triangle mesh, not a lat-lon grid | Yes | ungrib can't read the mesh | 3–5 days: regrid with CDO or DWD's tool (needs DWD's grid files), Vtable | ICON-EU is lat-lon but doesn't reach the Caribbean |
| **UK Met Office** | 1.78 / 0.14 | AWS (2-year archive, "research and evaluation"); DataHub serves GRIB2 | NetCDF on AWS, one file per variable per step; ~0.09° | Not confirmed | None | 4–6 days: convert NetCDF to WPS intermediate files in Python, confirm soil, possibly use GFS soil | Best at "any rain in 24 h" (CSI 0.59 at 0.2 mm), worst at 1 mm days |
| **AROME-Antilles** | 1.89 / 0.17 | Same public store, no key | ~2.5 km regional, 48 h | None in the open packets | — | Not a candidate | No soil, 19 levels only up to 100 hPa (our top is 50 hPa), 00 UTC run online only 06:30–07:20 UTC; a rival to our 1 km, not a parent |

Build notes for whichever is chosen:

- Store it as its own model name (e.g. `wrf_1km_ifs`) so its scores stay
  apart from the GFS runs; add the name to `TRIAL_MODELS`.
- `packages/wrf/gfs.py` becomes one fetcher among several, chosen in
  `config/wrf.yaml`, with the Vtable, cycle hour and lead per parent.
- Soil fields are the usual trouble: if a parent's are missing or don't
  read, WRF can take soil from GFS and the atmosphere from the parent
  (works, but mixing is a compromise).
- One parent a night: the PC has no time for two runs.

### ARPEGE as parent (built 2026-12-07, not yet run)

`parent: arpege` in config/wrf.yaml, or in one experiment of
config/wrf_experiments.yaml, takes the atmosphere and surface from ARPEGE
and only the soil (and land mask, snow, sea ice) from GFS:

- `arpege.py` walks each packet's GRIB2 headers with small range reads,
  downloads only the messages needed (3-hourly; T, RH, u, v, geopotential
  from 1000 to 50 hPa, 26 levels; sea-level and surface pressure, 2 m T and
  RH, 10 m wind, skin temperature, terrain), cuts them to exactly the grid
  points of the GFS filter's box and re-packs them with simple packing
  (the store's CCSDS packing may not be readable by ungrib). One file per
  lead, ~1.6 MB. Measured from the cloud on the 7 Dec 00 UTC run: 6 h
  took 9 min, almost all of it walking ~1 500 headers of the IP1 packet one
  by one; the packets are walked in parallel, so 54 h should take about as
  long. Then ~60 MB of data.
- ungrib runs twice: `Vtable.GFS_SOIL` on the GFS files (prefix GFS), then
  `Vtable.ARPEGE` on the ARPEGE files (prefix ARP); the two share no field,
  and metgrid reads both (`fg_name = 'ARP', 'GFS'`). Both tables are in
  `vtables.py` and written into the run folder.
- The cut files are archived in `~/nevis-wrf/arpege-archive` like the GFS
  ones. Météo-France's store keeps only ~2 weeks, so `nevis wrf arpege
  --cycle YYYYMMDDHH` banks a night without running WRF.
- The run log records `parent`.
- First PC test (2026-12-07, 7 Dec 00 UTC, 6 h, through real.exe): two
  fixes were needed. ungrib writes only fields its Vtable names, so
  `Vtable.ARPEGE` has an HGT row for the height it makes from GEOPT; and
  metgrid writes every field it gets, so ARPEGE runs use their own
  METGRID.TBL (WPS's, with `GEOPT output=no`), else GEOPT's 26 levels beside
  the 27-level fields broke the met_em write. Then real.exe: SUCCESS; SST
  298–303 K, lowest-level humidity 13.7–19.9 g/kg. The ARPEGE fetch took
  13 min (header walk). On the 1 km grid the GFS soil moisture is a flat
  0.242 on every land point (GFS 0.25° has no land at Nevis): likely the
  same in the GFS nightly, worth a look of its own.

What could still go wrong on the first real run (check `last_step.log`):
ungrib refusing a field code, metgrid asking for a land mask from the ARPEGE
source for SKINTEMP, or real.exe disliking the GFS soil under ARPEGE
terrain. All are fixable in the tables.

Screen test I_arpege_parent (queued 2026-12-12, after the A–H screen made
H the nightly's physics): H's physics with `parent: arpege` on the same
two nights (1–2 Dec), so it is compared with H's row in the screen, not the
control's. Météo-France keeps ~2 weeks, so those two cycles were banked on
the PC first (`nevis wrf arpege --cycle 2026120100`, `…0200`). promote.py
never adopts a parent test; switching the nightly's parent is a decision.

Sources (2026-12-07): the store's listing and the files themselves
(meteofrance-pnt.s3.rbx.io.cloud.ovh.net, prefix pnt/<run>/arpege/025/);
Météo-France, "Descriptif technique des paquets ARPEGE" (2024);
WPS 4.6 ungrib/Variable_Tables/Vtable.GFS and ungrib/src/rrpr.F (GEOPT → HGT).

Sources: ECMWF, "How to download ECMWF Open Data forecast required to
initialise WRF model" (confluence.ecmwf.int/x/QOoHIQ); WRF forum thread
"Change in soil variables from ECMWF Cycle 49r1"; data.gouv.fr "Paquets
Arpège – Résolution 0,25°"; AWS registry "Met Office Global Deterministic
10km"; WRF forum "ungrib does not understand projections of ICON model
data". Checked 2026-11-24; check again before building.

**Scored (from 2026-11-30)** in the Scores table, the weekly reports (every
window and station, as type "trial model", provider `wrf-home`) and the
resolution chart beside AROME. Its cases always use a run at least ~12 h
old. It is still kept out of the forecast median, the correction and the
headline "best model" lines.

## Not built yet

- Rain at the three stations as well as the house (the 1 km grid has them
  all; storing them needs one forecast run per point, like Open-Meteo).
