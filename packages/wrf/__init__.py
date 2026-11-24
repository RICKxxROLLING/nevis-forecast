"""Phase 3 trial: a home-run WRF 9/3/1 km model on the personal PC at Beach.

In development, not deployed (docs/PHASE3-WRF.md). It runs one cycle a day
from 00 UTC GFS in a Docker container on the PC and stores the house-point
forecast in the Unraid database as model `wrf_1km`, where it is scored like
every other model. Nothing here runs inside the forecast service.
"""
