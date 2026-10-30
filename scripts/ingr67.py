"""Section 67 ingredients per 00Z init and day: GEFS ivt_max, upslope_mflux_max, qpf_mean24 (the dataset definitions,
ero.features.day_features) -> data/processed/ingr67/<init>.npz ("<day>_<name>").

    python -m scripts.ingr67 check            # reproduction vs dataset_d15m on two 2025 inits
    python -m scripts.ingr67 build START END  # YYYY-MM-DD
"""
import datetime as dt
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ero import config as C, dataset, features, gefs, grid

OUT = C.PROCESSED / "ingr67"
NAMES = ("ivt_max", "upslope_mflux_max", "qpf_mean24")


def one(init_i):
    p = OUT / f"{init_i}.npz"
    if p.exists():
        return init_i, "have"
    init = dt.datetime(init_i // 10000, init_i // 100 % 100, init_i % 100)
    try:
        c = gefs.load_cycle(init, ext=True)
    except Exception as e:
        return init_i, f"no GEFS cycle ({e!r})"[:120]
    clim = dataset.load_clim()
    out = {}
    for day in (1, 2, 3, 4, 5):
        if not set(C.day_fhrs(day)) <= set(c["fhrs"].tolist()):
            continue
        F = features.day_features(c, day, init.date() + dt.timedelta(days=day - 1), clim)
        for n in NAMES:
            out[f"{day}_{n}"] = F[n].astype(np.float32)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **out)
    return init_i, f"ok ({len(out) // 3} days)"


def check():
    import pyarrow.dataset as ds
    for i in (20250115, 20250805):
        p = OUT / f"{i}.npz"
        p.unlink(missing_ok=True)
        one(i)
        z = np.load(p)
        d = ds.dataset(C.PROCESSED / "dataset_d15m.parquet").to_table(
            columns=["day", "iy", "ix", *NAMES], filter=ds.field("init") == i).to_pandas()
        worst = 0.0
        for day, q in d.groupby("day"):
            for n in NAMES:
                worst = max(worst, float(np.nanmax(np.abs(z[f"{day}_{n}"][q.iy.values, q.ix.values] - q[n].values))))
        print(f"{i}: rows {len(d)}, max |recomputed - dataset_d15m| {worst:.2e}", flush=True)
        if not worst < 1e-3:
            raise SystemExit("ingredient recomputation does not reproduce dataset_d15m; stopping (section 67)")


def build(start, end):
    d0, d1 = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
    inits = [int((d0 + dt.timedelta(days=k)).strftime("%Y%m%d")) for k in range((d1 - d0).days + 1)]
    with ProcessPoolExecutor(4) as ex:
        for k, (i, s) in enumerate(ex.map(one, inits), 1):
            if not s.startswith(("ok", "have")) or k % 25 == 0:
                print(f"[{k}/{len(inits)}] {i} {s}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    check() if sys.argv[1] == "check" else build(sys.argv[2], sys.argv[3])
