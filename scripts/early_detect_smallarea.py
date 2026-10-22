"""Section 33b: small-isolated-area rule for the first guess, scored with the event scorecard (section 33) and the
system scorecard (fixed footprints from the unmodified first guess, WPC 08Z and observations).
    V2A_TAG=2run python -m scripts.early_detect_smallarea      -> output/early_detect_smallarea.txt
"""
import os

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts import early_detect as E
from scripts.early_detect_consistency import fgb
from scripts.system_scorecard import systems_for, cat_of

L = grid.land_mask()
MIN_CELLS, MAX_PEAK, BUF = 15, 0.25, 60.0


COASTAL_FILE = C.PROCESSED / "coastal_mask.npy"  # scripts/coastal_small.py (section 51)


def small_rule(p):
    # section 51 test hook: env SMALL_RULE_COASTAL = "C-half" / "C-all" keeps coastal groups (unset = deployed rule)
    mode = os.environ.get("SMALL_RULE_COASTAL", "")
    coast = np.load(COASTAL_FILE) if mode else None
    m = (p >= 0.05) & L
    if not m.any():
        return p
    buf = grid.points_within(grid.LAT2D[m], grid.LON2D[m], km=BUF) & L
    lab, n = ndi.label(buf, structure=np.ones((3, 3)))
    out = p.copy()
    for k in range(1, n + 1):
        g = (lab == k) & m
        if g.sum() < MIN_CELLS and p[g].max() < MAX_PEAK:
            if mode:
                share = (g & coast).sum() / g.sum()
                if (mode == "C-half" and share >= 0.5) or (mode == "C-all" and share == 1.0):
                    continue
            out[g] = np.minimum(out[g], 0.049)
    return out


def main():
    stats, first, cands, rows_by_v, run = E.phase_b(run_default=False)
    stats.clear(); first.clear()

    def extra(f, d, fc):
        cur = fgb(f)
        return {} if cur is None else {"FGB": cur, "FGB+small": small_rule(cur)}
    run(["FGB", "FGB+small", "WPC"], extra)
    lines, score = E.report(stats, first, ["FGB", "FGB+small", "WPC"])
    mrgl = {c: np.mean([stats[(c, .05, d)][0] / max(stats[(c, .05, d)][0] + (stats[(c, .05, d)][1] - stats[(c, .05, d)][0])
                                                   + stats[(c, .05, d)][2], 1) for d in (1, 2, 3)]) for c in ("FGB", "FGB+small")}
    # system scorecard on fixed footprints
    u = np.load(C.PROCESSED / "ufvs_v2_masked.npz")
    U = dict(zip(u["dates"].tolist(), u["obs"].astype(bool)))
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    sysst = {(c, d): [0, 0, 0, 0, 0] for c in ("FGB", "FGB+small") for d in (1, 3)}  # n, over, right, bs_sum, removed_sys
    for v, (pp, fc) in rows_by_v.items():
        obs = U[v] & L
        for foot in systems_for(v, pp, fc, W):
            oc = cat_of(float(pp[foot].max()))
            for d in (1, 3):
                g = fgb(fc.get(d))
                if g is None:
                    continue
                for c, gg in (("FGB", g), ("FGB+small", small_rule(g))):
                    s = sysst[(c, d)]
                    fcat = cat_of(float(gg[foot].max()))
                    s[0] += 1; s[1] += fcat > oc; s[2] += fcat == oc; s[3] += float(np.mean((gg[foot] - obs[foot]) ** 2))
    lines.append("")
    for d in (1, 3):
        for c in ("FGB", "FGB+small"):
            n, ov, ok, bs, _ = sysst[(c, d)]
            lines.append(f"Systems Day {d} {c}: n={n}, overshoot {ov / n:.1%}, peak right {ok / n:.1%}, mean system Brier {bs / n:.5f}")
    adopt = mrgl["FGB+small"] > mrgl["FGB"] and score["FGB+small"] >= 0.99 * score["FGB"]
    lines.append(f"\nMRGL event CSI (Days 1-3 mean): {mrgl['FGB']:.4f} -> {mrgl['FGB+small']:.4f}; weighted CSI {score['FGB']:.4f} -> "
                 f"{score['FGB+small']:.4f} -> {'ADOPT' if adopt else 'do not adopt'} (section 33b)")
    (C.OUTPUT / "early_detect_smallarea.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
