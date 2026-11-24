# Phase 3 trial: WRF 9 / 3 / 1 km on the personal PC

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
   at 04:15 UTC (23:15 at Beach in winter, 00:15 in summer), running `scripts/wrf-nightly.ps1`, which keeps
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
before 04 UTC), pulls `main`, loads `.env`, and runs every step through
`store`. It skips a cycle that is already stored, and it never runs twice
at once. It finishes around 11:30 UTC, before the 12 UTC issue time the day-ahead table scores. Each night stores a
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

## Not built yet

- `wrf_1km` in `Settings.forecast_models()`, so the reports score it.
- Rain at the three stations as well as the house (the 1 km grid has them
  all; storing them needs one forecast run per point, like Open-Meteo).
