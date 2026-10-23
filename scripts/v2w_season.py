"""Section 53: data rule for the v2w season boundary (VALIDATION.md section 53, written before any result).
WEST ARI-only UFVS hits: share corroborated by an NWS FFW in the cell or an 8-neighbour, by calendar month.
    python -m scripts.v2w_season   -> output/v2w_season.txt
"""
import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts.fit_v12r import group_of

REPORT = C.OUTPUT / "v2w_season.txt"


def main():
    full, ffg, rep = (np.load(C.PROCESSED / f"{n}.npz") for n in ("ufvs_v2_masked", "ufvs_ffg_masked", "ufvs_reports"))
    fz = np.load(C.PROCESSED / "ffw_truth.npz")
    F = {int(d): o.astype(bool) for d, o in zip(fz["dates"], fz["obs"])}
    west = (group_of(grid.LAT2D, grid.LON2D) == "WEST") & grid.land_mask()
    acc = {}  # (year, month) -> [ari-only cells, corroborated, ffg/report cells, corroborated]
    for k, v in enumerate(full["dates"]):
        v = int(v)
        if v not in F:
            continue
        o, g, r = full["obs"][k].astype(bool), ffg["obs"][k].astype(bool), rep["obs"][k].astype(bool)
        near = ndi.binary_dilation(F[v], structure=np.ones((3, 3)))
        ao = o & west & ~g & ~r
        fr = (g | r) & west & o
        a = acc.setdefault((v // 10000, (v // 100) % 100), [0, 0, 0, 0])
        a[0] += int(ao.sum()); a[1] += int((ao & near).sum()); a[2] += int(fr.sum()); a[3] += int((fr & near).sum())
    lines = ["Section 53: WEST ARI-only UFVS hits corroborated by an FFW (cell or 8-neighbour), by month."]
    mon = {}
    for (y, m), a in acc.items():
        b = mon.setdefault(m, [0, 0, 0, 0])
        for i in range(4):
            b[i] += a[i]
    warm = [mon[m] for m in (6, 7, 8, 9) if m in mon]
    R = sum(b[1] for b in warm) / max(sum(b[0] for b in warm), 1)
    lines.append(f"reference Jun-Sep rate R = {R:.3f}; threshold 0.8 R = {0.8 * R:.3f}")
    lines.append(f"{'month':>5s} {'ARI-only':>9s} {'corrob.':>8s} {'rate':>6s} | FFG/report hits rate | per year")
    for m in range(1, 13):
        if m not in mon:
            continue
        b = mon[m]
        per = ", ".join(f"{y}: {a[1] / max(a[0], 1):.2f} ({a[0]})" for (y, mm), a in sorted(acc.items()) if mm == m)
        lines.append(f"{m:5d} {b[0]:9d} {b[1]:8d} {b[1] / max(b[0], 1):6.3f} | {b[3] / max(b[2], 1):.3f} ({b[2]}) | {per}")
    ok = lambda m: m in mon and mon[m][0] >= 100 and mon[m][1] / mon[m][0] >= 0.8 * R
    warm_months = [6, 7, 8, 9]
    for m in (5, 4):
        if ok(m):
            warm_months.append(m)
        else:
            break
    for m in (10, 11):
        if ok(m):
            warm_months.append(m)
        else:
            break
    added = sorted(set(warm_months) - {6, 7, 8, 9})
    lines.append(f"\nVERDICT: warm block (ARI-only hits kept) = months {sorted(warm_months)}; "
                 + (f"added {added} -> build truth v2w2; refit is a separate pre-registered step" if added else "unchanged (v2w stays)"))
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
