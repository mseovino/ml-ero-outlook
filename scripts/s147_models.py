"""Section 147 (descriptive): which input model has the most skill? (VALIDATION.md 147)
    python -m scripts.s147_models build   -> data/processed/research/s147_table.npz (regenerable)
    python -m scripts.s147_models         -> output/s147_models.txt
Part A: each model's 24-h rainfall vs Stage IV (cell means). Part B: each model's information vs PP v5 (impact).
"""
import datetime as dt
import json
import sys

import numpy as np
from scipy import ndimage as ndi

from ero import aiens, config as C, gefs, grid

TABLE = C.PROCESSED / "research" / "s147_table.npz"
OUTF = C.OUTPUT / "s147_models.txt"
D0, D1 = dt.date(2025, 7, 2), dt.date(2026, 9, 30)
ENS = ("gefs", "aigefs", "aifsens", "ifsens")
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def members_24h(z, day):
    fh = list(z["fhrs"])
    win = C.day_fhrs(day)
    if not all(h in fh for h in win):
        return None
    q = z["mem_apcp"][:, [fh.index(h) for h in win]].astype(np.float32)
    if np.isnan(q).all(axis=(1, 2, 3)).any():
        return None
    return np.nan_to_num(q).sum(1)


def build():
    from scripts.build_dryness import _cell_mean
    from scripts import s114_scorecard as S
    from scripts.s115_overlay import rows as srows, to_grids
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s124_pp import L, pp_backtest
    from scripts.s133_d45 import shadow
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    dates, T, _ = S.load_truth()
    ML, REG = S.ml_grids(), S.regions()
    R = srows(ML, dates, T, REG)
    zc = np.load(C.PROCESSED / "s115_C.npz")
    GC = to_grids(R, zc["p"], ML)
    AI, SV = aifs_grids([k for k in GC if k[1] <= 3]), sev_grids()
    days = [D0 + dt.timedelta(days=k) for k in range((D1 - D0).days + 3)]
    PP = pp_backtest({int(f"{d:%Y%m%d}") for d in days})
    iy, ix = np.where(L)
    cols = {k: [] for k in ("valid", "day", "iy", "ix", "st4", "pp", "fg", "sh",
                            *[f"{m}_{q}" for m in ENS for q in ("p25", "p50")], "gefs_mean", "aigefs_mean",
                            "aifs_tot", "r_aifs", "r_ag", "hrrr_tot", "r_hrrr")}
    nan = np.full(len(iy), np.nan, np.float32)
    st4 = {}
    for init in days[:-2]:
        if init > D1:
            break
        it = dt.datetime(init.year, init.month, init.day)
        s = f"{init:%Y%m%d}"
        src = {}
        p = gefs.cycle_path(it)
        if p.exists():
            with np.load(p) as z:
                src["gefs"] = {d: members_24h(z, d) for d in (1, 2, 3)}
        p = aiens.path("aigefs", it)
        if p.exists():
            with np.load(p) as z:
                src["aigefs"] = {d: members_24h(z, d) for d in (1, 2, 3)}
        ep = {}
        for m, key in (("aifsens", "aifsens_ep"), ("ifsens", "ifsens_ep")):
            p = aiens.path(key, it)
            if p.exists():
                with np.load(p) as z:
                    thr = list(z["thresholds_mm"])
                    ep[m] = {d: (z["prob"][thr.index(25), d - 1] / 100.0, z["prob"][thr.index(50), d - 1] / 100.0) for d in (1, 2, 3)}
        vp = C.PROCESSED / "v20_inputs_2run" / f"{s}.npz"
        v20 = dict(np.load(vp)) if vp.exists() else {}
        for d in (1, 2, 3):
            vd = init + dt.timedelta(days=d - 1)
            v = int(f"{vd:%Y%m%d}")
            if v not in st4:
                g = _cell_mean(vd)
                st4[v] = g.reshape(grid.NY, grid.NX) if g is not None else None
            if st4[v] is None and v not in PP:
                continue
            cols["valid"].append(np.full(len(iy), v, np.int32))
            cols["day"].append(np.full(len(iy), d, np.int8))
            cols["iy"].append(iy.astype(np.int16)); cols["ix"].append(ix.astype(np.int16))
            cols["st4"].append(st4[v][iy, ix] if st4[v] is not None else nan)
            cols["pp"].append(PP[v][iy, ix].astype(np.float32) if v in PP else nan)
            k = (v, d)
            cols["fg"].append(ML[k][iy, ix].astype(np.float32) if k in ML else nan)
            cols["sh"].append(np.nan_to_num(shadow(GC[k], ML[k], AI.get(k), SV.get(k), d, model))[iy, ix].astype(np.float32)
                              if k in GC and k in ML else nan)
            for m in ("gefs", "aigefs"):
                q = src.get(m, {}).get(d)
                cols[f"{m}_p25"].append((q >= 25).mean(0)[iy, ix] if q is not None else nan)
                cols[f"{m}_p50"].append((q >= 50).mean(0)[iy, ix] if q is not None else nan)
                cols[f"{m}_mean"].append(q.mean(0)[iy, ix] if q is not None else nan)
            for m in ("aifsens", "ifsens"):
                e = ep.get(m, {}).get(d)
                cols[f"{m}_p25"].append(e[0][iy, ix].astype(np.float32) if e is not None else nan)
                cols[f"{m}_p50"].append(e[1][iy, ix].astype(np.float32) if e is not None else nan)
            g = lambda key: v20[key][iy, ix].astype(np.float32) if key in v20 else nan
            cols["aifs_tot"].append(g(f"{d}_aifs_tot")); cols["r_aifs"].append(g(f"{d}_r_aifs_pk6"))
            cols["r_ag"].append(g(f"{d}_r_ag_pk6"))
            cols["hrrr_tot"].append(g("1_hrrr_tot") if d == 1 else nan); cols["r_hrrr"].append(g("1_r_hrrr_pk1") if d == 1 else nan)
        if init.day == 1:
            print(f"built through {init}", flush=True)
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(TABLE, **{k: np.concatenate(v) for k, v in cols.items()})
    print(f"wrote {TABLE}", flush=True)


# ---------------------------------------------------------------- scoring helpers
def boot(per_day_a, per_day_b, stat, seeds=(147, 2), n=1000):
    """per_day_*: (ndays, k) sums; stat(sum vector) -> score. CI of stat(a) - stat(b), day blocks."""
    out = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        bs = []
        for _ in range(n):
            j = rng.integers(0, len(per_day_a), len(per_day_a))
            bs.append(stat(per_day_a[j].sum(0)) - stat(per_day_b[j].sum(0)))
        out.append(np.percentile(bs, [2.5, 97.5]))
    return out


def bss_stat(s):   # s = [sum (p-y)^2, sum y, n]
    yb = s[1] / max(s[2], 1)
    return 1 - s[0] / max(s[2] * yb * (1 - yb), 1e-9)


def ets_stat(s):   # s = [h, f, o, n]
    h, f, o, n = s
    r = f * o / max(n, 1)
    return (h - r) / max(f + o - h - r, 1e-9)


def per_day(vday, arr):
    u, inv = np.unique(vday, return_inverse=True)
    out = np.zeros((len(u), arr.shape[1]))
    np.add.at(out, inv, arr)
    return out


def ci_txt(c):
    tag = " *" if all(x[0] > 0 for x in c) else (" -" if all(x[1] < 0 for x in c) else "")
    return f"[{c[0][0]:+.3f},{c[0][1]:+.3f}]/[{c[1][0]:+.3f},{c[1][1]:+.3f}]{tag}"


def lg(p):
    p = np.clip(np.nan_to_num(p, nan=0.0), 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


def nmax_rows(T, col, rows):
    """5x5 neighbourhood max of a column, per (valid, day) grid."""
    out = np.full(rows.sum(), np.nan, np.float32)
    v, d, iy, ix, x = T["valid"][rows], T["day"][rows], T["iy"][rows], T["ix"][rows], T[col][rows]
    key = v.astype(np.int64) * 10 + d
    order = np.argsort(key, kind="stable")
    bounds = np.flatnonzero(np.diff(key[order])) + 1
    for g in np.split(order, bounds):
        G = np.full((grid.NY, grid.NX), -1.0, np.float32)
        G[iy[g], ix[g]] = np.nan_to_num(x[g], nan=-1)
        M = ndi.maximum_filter(G, 5, mode="nearest")
        out[g] = M[iy[g], ix[g]]
    return out


def part_a(T):
    log("\n================ PART A: 24-h rainfall vs Stage IV (cell means, land) ================")
    warm = np.isin(T["valid"] // 100 % 100, (6, 7, 8, 9))
    for d in (1, 2, 3):
        for sname, sm in (("all", np.ones_like(warm)), ("warm", warm), ("cool", ~warm)):
            base = (T["day"] == d) & np.isfinite(T["st4"]) & sm
            log(f"\n--- Day {d}, {sname} ---")
            for thr in (25, 50):
                y = (T["st4"] >= thr).astype(float)
                log(f"  P(>= {thr} mm) Brier skill (vs climatology of the same rows); minus GEFS CI (seed 147 / 2):")
                g = base & np.isfinite(T[f"gefs_p{thr}"])
                for m in ENS:
                    r = g & np.isfinite(T[f"{m}_p{thr}"])
                    pa, pb, yy, vd = T[f"{m}_p{thr}"][r], T[f"gefs_p{thr}"][r], y[r], T["valid"][r]
                    A = per_day(vd, np.column_stack([(pa - yy) ** 2, yy, np.ones_like(yy)]))
                    B = per_day(vd, np.column_stack([(pb - yy) ** 2, yy, np.ones_like(yy)]))
                    c = "" if m == "gefs" else "  minus GEFS " + ci_txt(boot(A, B, bss_stat))
                    log(f"    {m:8s} BSS {bss_stat(A.sum(0)):+.3f} ({len(A)} days){c}")
                log(f"  >= {thr} mm deterministic: ETS / frequency bias; minus GEFS-mean CI:")
                dets = [("gefs mean", "gefs_mean"), ("aigefs mean", "aigefs_mean"), ("aifs single", "aifs_tot")] + ([("hrrr", "hrrr_tot")] if d == 1 else [])
                g = base & np.isfinite(T["gefs_mean"])
                for nm, col in dets:
                    r = g & np.isfinite(T[col])
                    o, vd = y[r], T["valid"][r]
                    def hfon(x):
                        f = (x >= thr).astype(float)
                        return per_day(vd, np.column_stack([f * o, f, o, np.ones_like(o)]))
                    A, B = hfon(T[col][r]), hfon(T["gefs_mean"][r])
                    s = A.sum(0)
                    c = "" if col == "gefs_mean" else "  minus GEFS mean " + ci_txt(boot(A, B, ets_stat))
                    log(f"    {nm:12s} ETS {ets_stat(s):.3f} bias {s[1] / max(s[2], 1):.2f} ({len(A)} days){c}")


FEATS = {"gefs": ["gefs_p25", "gefs_p50"], "aigefs": ["aigefs_p25", "aigefs_p50", "r_ag"],
         "aifsens": ["aifsens_p25", "aifsens_p50"], "ifsens": ["ifsens_p25", "ifsens_p50"],
         "aifs_single": ["aifs_tot", "r_aifs"], "hrrr": ["hrrr_tot", "r_hrrr"]}


def design(T, rows, names):
    cols = []
    for m in names:
        for f in FEATS[m]:
            x = T[f][rows]
            if f.startswith("r_"):
                cols.append(np.clip(np.nan_to_num(x), 0, 5))
            elif f.endswith("_tot"):
                cols.append(np.log1p(np.nan_to_num(x) / 25.4))
                cols.append(np.log1p(np.nan_to_num(nmax_rows(T, f, rows)) / 25.4))
            else:
                cols.append(lg(x))
                cols.append(lg(nmax_rows(T, f, rows)))
    return np.column_stack(cols)


def lomo(X, y, month):
    from sklearn.linear_model import LogisticRegression
    p = np.zeros(len(y))
    for mm in np.unique(month):
        te = month == mm
        lr = LogisticRegression(C=1.0, max_iter=500).fit(X[~te], y[~te])
        p[te] = lr.predict_proba(X[te])[:, 1]
    return p


def part_b(T):
    from sklearn.metrics import roc_auc_score
    log("\n================ PART B: information vs PP v5 (impact), leave-one-month-out logistic ================")
    for d in (1, 2, 3):
        names = ["gefs", "aigefs", "aifsens", "ifsens", "aifs_single"] + (["hrrr"] if d == 1 else [])
        need = [f for m in names for f in FEATS[m]] + ["pp", "fg", "sh"]
        rows = (T["day"] == d) & np.all([np.isfinite(T[f]) for f in need], axis=0)
        month = (T["valid"][rows] // 100)
        vd = T["valid"][rows]
        log(f"\n--- Day {d}: {rows.sum():,} cells, {len(np.unique(vd))} days with every source ---")
        Xs = {m: design(T, rows, [m]) for m in names}
        for tname, t in (("SLGT+", 2), ("MRGL+", 1)):
            y = (T["pp"][rows] >= t).astype(int)
            sums = lambda p: per_day(vd, np.column_stack([(p - y) ** 2, y, np.ones_like(p)]))
            P = {}
            log(f"  target PP v5 {tname} (base rate {y.mean():.4f}); model alone: BSS / ROC area")
            for m in names:
                P[m] = lomo(Xs[m], y, month)
                log(f"    {m:12s} BSS {bss_stat(sums(P[m]).sum(0)):+.3f}  AUC {roc_auc_score(y, P[m]):.3f}")
            for ref, col in (("first guess", "fg"), ("shadow", "sh")):
                pr = lomo(np.column_stack([lg(T[col][rows])]), y, month)
                log(f"    [ref] {ref:12s} BSS {bss_stat(sums(pr).sum(0)):+.3f}  AUC {roc_auc_score(y, pr):.3f}")
            if t != 2:
                continue
            Xall = np.column_stack([Xs[m] for m in names])
            pall = lomo(Xall, y, month)
            A = sums(pall)
            log(f"  all models together: BSS {bss_stat(A.sum(0)):+.3f}  AUC {roc_auc_score(y, pall):.3f}; unique contribution "
                f"(all minus all-but-one; CI seeds 147 / 2):")
            for m in names:
                pm = lomo(np.column_stack([Xs[n] for n in names if n != m]), y, month)
                B = sums(pm)
                log(f"    without {m:12s} BSS {bss_stat(B.sum(0)):+.3f}  -> {m} adds {bss_stat(A.sum(0)) - bss_stat(B.sum(0)):+.4f} "
                    f"{ci_txt(boot(A, B, bss_stat))}")


def main():
    T = dict(np.load(TABLE))
    log(f"Section 147: input-model skill (descriptive). Table {TABLE.name}: {len(T['valid']):,} rows; "
        f"valid {T['valid'].min()}..{T['valid'].max()}. '*' = CI above 0 for both seeds, '-' = below 0 for both.")
    part_a(T)
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")
    part_b(T)
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    build() if len(sys.argv) > 1 and sys.argv[1] == "build" else main()
