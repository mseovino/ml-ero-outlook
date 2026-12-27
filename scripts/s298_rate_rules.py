"""Section 298: two forecaster rules of thumb for hourly rain rates against our winter Moderates, Days 1-2 (VALIDATION.md 298, plan committed first).
    V2A_TAG=2run python -m scripts.s298_rate_rules"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import numpy as np

from scripts.s268_ceiling import L, PR, C
from scripts.s279_east_options import E, samples, setup
from scripts.west_area import NAMES

USE = ("cape", "pwat", "llj")


def table(d):
    """{valid: (box index, columns of USE)} since 2021."""
    z = np.load(PR / "s282" / f"table_{d}.npz")
    k = z["v"] > 20200101
    v, i, x = z["v"][k], z["i"][k], z["X"][k][:, [NAMES.index(n) for n in USE]].astype(float)
    e = np.flatnonzero(np.diff(v, prepend=-1, append=-1))
    return {int(v[a]): (i[a:b], x[a:b]) for a, b in zip(e[:-1], e[1:])}


def main():
    P, _, _, east, *_ = setup()
    rows, out, miss = [], [], 0
    for d in (1, 2):
        Q = table(d)
        for s, days in samples(d).items():
            for v, g in days if s != "copy2" else []:
                m = east & (np.nan_to_num(g.astype(float)) >= .40 - E)
                if not m.any() or v not in Q:
                    miss += int(m.any())
                    continue
                F = np.full((L.size, 3), np.nan)
                F[Q[v][0]] = Q[v][1]
                for a in np.flatnonzero(m):
                    rows.append((s == "ours", P[v].flat[a] >= 3, v, *F[a]))
    A = np.array(rows, float)
    ours, y, cape, pw, kt = A[:, 0] > 0, A[:, 1] > 0, A[:, 3], A[:, 4] / 25.4, A[:, 5] * 1.944
    ok = np.isfinite(cape + pw + kt)
    out.append(f"boxes {len(A)}, with all inputs {ok.sum()}, days without inputs {miss}; medians CAPE {np.nanmedian(cape):.0f} J/kg, PWAT {np.nanmedian(pw):.2f} in, 850 wind {np.nanmedian(kt):.0f} kt")
    rate = pw * np.minimum(.20 + .175 * cape / 100, 1)
    R = {"A": (kt >= 70) | ((kt >= 50) & (cape >= 100)) | ((kt >= 35) & (cape >= 500)), "B 0.5 in": rate >= .5, "B 1.0 in": rate >= 1.0}
    sh = lambda k: f"{y[k].sum()}/{k.sum()} ({100 * y[k].mean() if k.any() else 0:.0f}%)"
    for n, r in R.items():
        for t, k in (("winters 2021-25", ~ours & ok), ("our own maps", ours & ok)):
            out.append(f"{n:9s} {t:16s} meets it {sh(k & r)}, does not {sh(k & ~r)}")
    print("\n".join(out))
    (C.OUTPUT / "s298.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
