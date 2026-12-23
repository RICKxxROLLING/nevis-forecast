"""Upwind-radar test, step 1b. Only SELECTs. No house position is written.

In WSL, ~/nevis-forecast, NEVIS_DSN set:  .venv/bin/python dump_db.py OUTDIR
"""
import csv, gzip, os, sys
import psycopg

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
Q = {
 "obs.csv.gz": """SELECT o.key, o.hour_end, o.value, (o.complete AND NOT EXISTS (
      SELECT 1 FROM obs_qc_flag f WHERE f.key=o.key AND f.hour_end=o.hour_end)) AS ok
    FROM obs_hourly o WHERE o.key IN ('pws_rain_today','pws2_rain_today','pws3_rain_today','pws4_rain_today')
      AND o.hour_end > '2026-11-29' ORDER BY 1,2""",
 "fc.csv.gz": """SELECT r.provider, r.model, r.fetched_at, v.variable, v.valid_time, v.value
    FROM forecast_run r JOIN forecast_value v USING (run_id)
    WHERE r.fetched_at > '2026-11-29' AND r.latitude BETWEEN 16.5 AND 18 AND r.longitude BETWEEN -63.5 AND -62
      AND v.valid_time > r.fetched_at AND v.valid_time <= r.fetched_at + INTERVAL '16 hours'
      AND (v.variable = 'precipitation' OR v.variable LIKE 'wind\\_speed%' OR v.variable LIKE 'wind\\_direction%')
    ORDER BY 2,3,4,5""",
}
with psycopg.connect(os.environ["NEVIS_DSN"], options="-c default_transaction_read_only=on") as c:
    for name, q in Q.items():
        cur = c.execute(q)
        with gzip.open(os.path.join(out, name), "wt", newline="") as f:
            w = csv.writer(f); w.writerow([d.name for d in cur.description])
            n = 0
            for row in cur:
                w.writerow([x.isoformat() if hasattr(x, "isoformat") else x for x in row]); n += 1
        print(name, n, "rows")
