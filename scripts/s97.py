"""Section 97: post-hoc re-read of S1E / S2E (section 95 saved grids) under rule (6'): cool WEST / cool PLAINS fail when
P(delta < -0.002) >= 80% (impact fair BSS, 14-day blocks, 1000 replicates, rng 9191). No refit.
    V2A_TAG=2run python -m scripts.s97   -> output/s97.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import numpy as np

from ero import config as C, grid

REPORT = C.OUTPUT / "s97.txt"
M = 0.002


def boot_delta(new, old, reps=1000, seed=9191):
    """Block-bootstrap distribution of fair BSS(new) - fair BSS(old) (p_worse's 14-day blocks)."""
    rng = np.random.default_rng(seed)
    j = new.join(old, lsuffix="_n", rsuffix="_o")
    days = j.index.get_level_values("valid").unique().to_numpy()
    bl = [days[i:i + 14] for i in range(0, len(days), 14)]
    v = j.index.get_level_values("valid")
    out = np.empty(reps)
    for r in range(reps):
        pick = np.concatenate([bl[i] for i in rng.integers(0, len(bl), len(bl))])
        s = j[v.isin(pick)]
        out[r] = s.e_o.sum() / s.ec_o.sum() - s.e_n.sum() / s.ec_n.sum()
    return out


def main():
    from scripts import fit_v12, fit_v20
    from scripts.fit_v12_addons import bss
    from scripts.fit_v12r import group_of
    from scripts.impact_gate import impact_labels
    from scripts.ne_analogs import frame
    assert C.TRUTH == "ufvs_v2w_masked"
    lines = ["Section 97: post-hoc re-read of S1E / S2E under rule (6') (VALIDATION.md section 97)."]
    P = {k: np.load(C.PROCESSED / f"early_detect_preds_s95_{k}.npz")["p_v20"].astype(float) for k in ("current", "S1E", "S2E")}
    df, _ = fit_v12.load("v10")
    fr = frame()
    lab, _, _ = impact_labels(fr)
    imp = np.zeros(len(df)); imp[fr.k.values] = lab
    d13 = (df.day <= 3).to_numpy() & np.isfinite(P["current"])
    warm = np.isin((df.valid // 100 % 100).to_numpy(), (6, 7, 8, 9))
    grp = np.full(len(df), "", object)
    grp[d13] = group_of(grid.LATS[df.iy.values[d13]], grid.LONS[df.ix.values[d13]])
    T0p = fit_v20.cat_table(P["current"], imp, df, d13)
    lines.append(f"check vs section 95: pooled impact current {bss(T0p):.4f}, S1E {bss(fit_v20.cat_table(P['S1E'], imp, df, d13)):.4f}, "
                 f"S2E {bss(fit_v20.cat_table(P['S2E'], imp, df, d13)):.4f} (section 95: .0873 / .0885 / .0885)")
    for k in ("S1E", "S2E"):
        ok = True
        for g in ("WEST", "PLAINS"):
            mm = d13 & (grp == g) & ~warm
            T0, T1 = fit_v20.cat_table(P["current"], imp, df, mm), fit_v20.cat_table(P[k], imp, df, mm)
            b = boot_delta(T1, T0)
            pm = float(np.mean(b < -M))
            ok &= pm < 0.80
            q = np.quantile(b, [0.05, 0.5, 0.95])
            lines.append(f"{k} {g} cool: {bss(T0):.4f} -> {bss(T1):.4f}, delta {bss(T1) - bss(T0):+.4f} "
                         f"(5/50/95% {q[0]:+.4f} / {q[1]:+.4f} / {q[2]:+.4f}), P(delta < -.002) {pm:.0%}, P(delta < 0) {np.mean(b < 0):.0%}")
        lines.append(f"{k}: rule (6') {'pass' if ok else 'FAIL'}; rules (1)-(5), (7) passed in section 95 -> "
                     + ("qualifies for the shadow route (post-hoc)" if ok else "does not qualify"))
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
