"""Does WPC draw for impacts? (informal test, 2026-10-14)

UFVS-verified cells (official masked) split into impact-backed (FFW polygon or reports layer) and coverage-only.
POD of WPC 08Z and of our first-guess base at SLGT+ / MDT+ for each kind, by lead; preference = POD(impact) /
POD(coverage-only). If WPC draws for impacts, its preference is much higher than ours (a coverage-trained model).
Also: among cells WPC drew vs cells only we drew (SLGT+), the share of UFVS hits that were impact-backed.
    python -m scripts.impact_preference   -> output/impact_preference.txt
"""
import numpy as np
import pandas as pd

from ero import config as C

REPORT = C.OUTPUT / "impact_preference.txt"
THR = [0.05, 0.15, 0.40, 0.70]


def load(name):
    z = np.load(C.PROCESSED / f"{name}.npz")
    return dict(zip(z["dates"].tolist(), z["obs"].astype(bool)))


def main():
    z = np.load(C.PROCESSED / "early_detect_preds.npz")
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    U, F, R = load("ufvs_v2_masked"), load("ffw_truth"), load("ufvs_reports")
    df = pd.DataFrame({k: z[k] for k in ("day", "valid", "iy", "ix", "p_v20")})
    df = df[(df.day <= 3) & np.isfinite(df.p_v20)]
    lines = ["Impact preference: POD on UFVS-verified cells, impact-backed (FFW or reports) vs coverage-only."]
    for day in (1, 2, 3):
        rows = []
        for (v, d), idx in df[df.day == day].groupby(["valid", "day"]).indices.items():
            if v not in U or v not in F or v not in R or (v, d) not in W:
                continue
            q = df[df.day == day]
            iy, ix = q.iy.values[idx], q.ix.values[idx]
            u = U[v][iy, ix]
            if not u.any():
                continue
            imp = (F[v][iy, ix] | R[v][iy, ix])
            rows.append(pd.DataFrame({"u": u, "imp": imp, "ours": np.searchsorted(THR, q.p_v20.values[idx], side="right"),
                                      "wpc": W[(v, d)][iy, ix]}))
        t = pd.concat(rows, ignore_index=True)
        t = t[t.u]
        lines.append(f"\n== Day {day}: UFVS-verified cells {len(t)}, impact-backed {t.imp.mean():.0%}")
        for lv, nm in ((1, "MRGL+"), (2, "SLGT+"), (3, "MDT+")):
            pi = {k: np.mean(t[t.imp][k] >= lv) for k in ("ours", "wpc")}
            pc = {k: np.mean(t[~t.imp][k] >= lv) for k in ("ours", "wpc")}
            lines.append(f"   {nm:6s} POD impact-backed ours {pi['ours']:.2f} WPC {pi['wpc']:.2f} | coverage-only ours {pc['ours']:.2f} "
                         f"WPC {pc['wpc']:.2f} | preference (impact/coverage) ours {pi['ours'] / max(pc['ours'], 1e-9):.2f}x, "
                         f"WPC {pi['wpc'] / max(pc['wpc'], 1e-9):.2f}x")
        a = t[(t.wpc >= 2)]
        b = t[(t.ours >= 2) & (t.wpc < 2)]
        lines.append(f"   UFVS hits inside WPC SLGT+: {len(a)}, impact-backed {a.imp.mean():.0%} | inside our SLGT+ but not WPC's: "
                     f"{len(b)}, impact-backed {b.imp.mean():.0%}")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
