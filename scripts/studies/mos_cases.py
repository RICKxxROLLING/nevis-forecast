"""Print the service's own stored day-ahead cases, to score a MOS model on
them elsewhere (1 Jan 2027). Only reads: the session is read-only.

In WSL, from the checkout, with NEVIS_DSN set:  python3 mos_cases.py
"""
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

os.environ["PGOPTIONS"] = "-c default_transaction_read_only=on"
from nevis_forecast.config import load_settings  # noqa: E402
from nevis_forecast.db import Database  # noqa: E402
from nevis_forecast.mos import features as F  # noqa: E402

s = load_settings(Path("config/settings.yaml"))
s.pairing["precipitation"] = "pws4_rain_today"           # the cottage, the gauge scored live
c = F.build_cases(s, Database(os.environ["NEVIS_DSN"]), datetime(2026, 11, 18, tzinfo=UTC), datetime.now(UTC))
cols = ["observed"] + [x for x in c if x.startswith("qpf_") and x not in ("qpf_mean", "qpf_spread")] + [
    "wind_u", "wind_v", "rh", "msl_tend"]
c[cols].round(2).to_csv(sys.stdout, date_format="%m-%d")
