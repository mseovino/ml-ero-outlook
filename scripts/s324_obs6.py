"""Observed largest 6-hour rain per land box, 9/2021 to the last Stage IV day (324 correction: table 268 has no days from 1/2026 to 9/27/2026).
    V2A_TAG=2run python -m scripts.s324_obs6          -> data/processed/s324/obs6.npz (v, q6 as log(1 + mm))"""
import os

os.environ.setdefault("V2A_TAG", "2run")
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts.s268_ceiling import IX, IY, PR, day


def one(v):
    from ero import features3, stage4
    x = stage4.load_day(day(v))
    if x is None:
        return v, None, 0
    q24, q6 = (np.nan_to_num(a)[IY, IX] for a in (features3._to_grid(x[0])[0], features3._to_grid(x[1])[1]))
    w = q24 >= 25.4
    return v, np.log1p(q6).astype(np.float32), (q6[w] < .249 * q24[w]).mean() if w.any() else 0


def main():
    with np.load(PR / "s268" / "table.npz") as z:
        v0, q0 = z["v"], z["q6"]
    keep = v0 < 20260101
    days = [int(p.stem[4:]) for p in sorted((PR / "stage4").glob("st4_2026*.npz")) if len(p.stem) == 12]
    probe = [int(t) for t in v0[keep][::60]]                              # parity with the table
    with ProcessPoolExecutor(5) as ex:
        R = list(ex.map(one, days + probe, chunksize=8))
    at = {int(t): n for n, t in enumerate(v0)}
    print("parity, largest difference on", len(probe), "table days:", max(np.abs(a - q0[at[t]]).max() for t, a, _ in R[len(days):]))
    bad = [t for t, a, s in R[:len(days)] if a is None or s > .05]
    good = [(t, a) for t, a, s in R[:len(days)] if a is not None and s <= .05]
    print(f"2026: {len(good)} days added, {len(bad)} left out (no or incomplete 6-hour rain): {bad}")
    np.savez_compressed(PR / "s324" / "obs6.npz", v=np.concatenate([v0[keep], [t for t, _ in good]]), q6=np.concatenate([q0[keep], np.stack([a for _, a in good])]))


if __name__ == "__main__":
    main()
