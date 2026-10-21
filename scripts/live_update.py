"""INFORMAL Day 1 16Z update (2026-10-21, user request; not validated, display only).

The 00Z run's first guess for Day 1, recomputed with the 06Z + 12Z HRRR in place of the 18Z + 00Z HRRR (Stage A and the
v2.0 HRRR inputs); GEFS, AI ensembles, FFG and Model B inputs stay those of the 00Z run. The models were trained on
18Z/00Z HRRR, so this applies them at shorter HRRR lead times than they were fit for. Runs ~14:30Z (12Z HRRR f24 is
posted ~13:30Z). Writes output/updates/<init>_16z/ (the 00Z archive is not touched).
    python -m scripts.live_update [--init YYYY-MM-DD]
"""
import argparse
import datetime as dt
import json

from ero import config as C

LIVE = C.OUTPUT / "live"
UPD = C.OUTPUT / "updates"


def run16(init):
    from scripts import live_modelb, live_v20
    archive = LIVE / f"{init:%Y%m%d}"
    if not archive.exists():
        raise SystemExit(f"no 00Z archive {archive}; the nightly run must come first")
    out = UPD / f"{init:%Y%m%d}_16z"
    out.mkdir(parents=True, exist_ok=True)
    meta = live_v20.run(init, out, update="16z")
    live_modelb.V20_INPUTS = C.PROCESSED / "v20_inputs_live_2run_u16"
    live_modelb.run(init, out, v12_dir=archive, v20_dir=out, base="v20")
    info = {"created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "init": f"{init:%Y-%m-%d %HZ}", "update": "16z informal",
            "hrrr_runs": ["06Z", "12Z"], "hrrr_missing_hours_by_run": meta.get("hrrr_missing_hours_by_run"),
            "warning": meta.get("warning"), "note": "Day 1 only; models fit on 18Z/00Z HRRR; not validated"}
    (out / "meta_update.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(f"16Z update written to {out}: {info}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", type=dt.date.fromisoformat)
    a = ap.parse_args()
    d = a.init or dt.datetime.now(dt.timezone.utc).date()
    run16(dt.datetime.combine(d, dt.time(0)))
