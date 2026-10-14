"""Does WPC trade coverage for impacts? (informal test, 2026-10-14)

Same valid days, Days 1-3: WPC 08Z categories vs our out-of-sample first-guess base (v2.0, categories at 5/15/40/70%),
scored against four truths: official masked UFVS, v2w, FFW-only, FFW or reports (impact). Metrics independent of
nominal probabilities: category-resolution skill (1 - sum (o_cat - y)^2 / sum (o_bar - y)^2, o_cat = observed frequency
per category on these days; WPC 'none' and ours < 5% are a category), and POD / precision at SLGT+ and MDT+.
Hypothesis "impacts over coverage": WPC's standing vs ours improves from UFVS to the impact truths.
    python -m scripts.philosophy_test   -> output/philosophy_test.txt
"""
import numpy as np
import pandas as pd

from ero import config as C, grid

REPORT = C.OUTPUT / "philosophy_test.txt"
THR = [0.05, 0.15, 0.40, 0.70]


def load(name, key="obs"):
    z = np.load(C.PROCESSED / f"{name}.npz")
    return dict(zip(z["dates"].tolist(), z[key].astype(bool)))


def res_skill(cat, y):
    t = pd.DataFrame({"c": cat, "y": y})
    o = t.groupby("c").y.transform("mean").to_numpy()
    return 1 - np.sum((o - y) ** 2) / np.sum((y.mean() - y) ** 2)


def main():
    L = grid.land_mask()
    z = np.load(C.PROCESSED / "early_detect_preds.npz")
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    F, R = load("ffw_truth"), load("ufvs_reports")
    truths = {"official UFVS": load("ufvs_v2_masked"), "v2w": load("ufvs_v2w_masked"), "FFW only": F,
              "FFW or reports": {v: F[v] | R[v] for v in R if v in F}}
    df = pd.DataFrame({k: z[k] for k in ("day", "valid", "iy", "ix", "p_v20")})
    df = df[(df.day <= 3) & np.isfinite(df.p_v20)]
    common = set.intersection(*[set(t) for t in truths.values()])
    lines = ["Impacts over coverage? WPC 08Z vs our first-guess base, same days and cells (Days 1-3 pooled and by lead).",
             f"Valid days: {len({v for v in df.valid.unique() if v in common})}."]
    for day in (1, 2, 3, 0):
        q = df if day == 0 else df[df.day == day]
        rows = []
        for (v, d), idx in q.groupby(["valid", "day"]).indices.items():
            if v not in common or (v, d) not in W:
                continue
            iy, ix = q.iy.values[idx], q.ix.values[idx]
            rows.append(pd.DataFrame({"ours": np.searchsorted(THR, q.p_v20.values[idx], side="right"),
                                      "wpc": W[(v, d)][iy, ix], **{k: t[v][iy, ix] for k, t in truths.items()}}))
        t = pd.concat(rows, ignore_index=True)
        lines.append(f"\n== {'Days 1-3' if day == 0 else f'Day {day}'} ({len(t)} cells)")
        lines.append(f"   {'truth':15s} | {'resolution skill ours / WPC':>28s} | {'SLGT+ POD ours/WPC':>18s} {'prec ours/WPC':>14s} | "
                     f"{'MDT+ POD ours/WPC':>17s} {'prec ours/WPC':>14s}")
        for k in truths:
            y = t[k].to_numpy().astype(float)
            so, sw = res_skill(t.ours.values, y), res_skill(t.wpc.values, y)
            out = []
            for lv in (2, 3):
                mo, mw = t.ours.values >= lv, t.wpc.values >= lv
                out.append(f"{y[mo].sum() / max(y.sum(), 1):.2f}/{y[mw].sum() / max(y.sum(), 1):.2f} "
                           f"{y[mo].mean() if mo.any() else 0:.2f}/{y[mw].mean() if mw.any() else 0:.2f}")
            lines.append(f"   {k:15s} | {so:12.4f} / {sw:.4f} ({sw / so:.2f}x) | {out[0]:>33s} | {out[1]:>32s}")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
