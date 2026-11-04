"""Section 90 power analysis (VALIDATION.md section 90, margins fixed 63708db): sample A, design only. Paired current
(D2b Slight ceiling .39) vs candidate (Tier A regime cells, Oct-Apr, at .14), 14-day valid-date blocks, accrual per
region, operating characteristics of the frozen failure rules for 1-4 simulated cool seasons under three scenarios.
    V2A_TAG=2run python -m scripts.s90_power      -> output/s90_power.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import numpy as np
import pandas as pd

from ero import config as C, grid

REPORT = C.OUTPUT / "s90_power.txt"
TIER_A = ("PLAINS", "MDWST", "NE")
COOL = (10, 11, 12, 1, 2, 3, 4)
SAMPLE = (20250702, 20261004)
M_BSS, M_POD, Z80 = 0.002, np.log(0.95), 0.8416  # margins; P(x < margin) >= 80% <=> est <= margin - 0.8416 SE
SCEN = {"none": (0.0, 1.0), "small (inside margins)": (-0.001, 0.975), "material": (-0.004, 0.90)}
NSIM, SEED = 4000, 9001
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def blocks_of(valid):
    days = np.sort(np.unique(valid))
    pos = {d: k // 14 for k, d in enumerate(days)}
    return np.array([pos[v] for v in valid]), len(days), (len(days) + 13) // 14


def main():
    from scripts import fit_v12, fit_v20, hfa
    from scripts.doctrine_gate import gates
    from scripts.early_detect import CACHE
    from scripts.ec_instability import deployed
    from scripts.fit_v12r import group_of
    from scripts.impact_gate import impact_labels
    from scripts.ne_analogs import frame
    from scripts.truth_v2w_maps import truth_labels
    assert C.TRUTH == "ufvs_v2w_masked"
    log("Section 90 power analysis (sample A, design only - not confirmation; margins fixed in 63708db).")
    z0 = np.load(CACHE)
    z = {**{k: z0[k] for k in z0.files}, "p_v20": np.load(hfa.OOF_U)["p_v20"]}
    yw, _ = truth_labels("ufvs_v2w_masked", z)
    df, _ = fit_v12.load("v10")
    fr = frame()
    fr["p_v20"] = z["p_v20"][fr.k.values]
    pre = deployed(fr, z["p_v20"].astype(float), yw)
    conv, _, _ = gates(fr, pre[fr.k.values], z["sev"][fr.k.values])
    k = fr.k.values
    cur = pre.copy(); cur[k[conv]] = np.minimum(pre[k[conv]], 0.39)  # live D2b
    month = (df.valid.values // 100) % 100
    reg = group_of(grid.LATS[df.iy.values], grid.LONS[df.ix.values])
    fmon = (fr.valid.values // 100) % 100
    ta = conv & np.isin(fr.region.to_numpy(), TIER_A) & np.isin(fmon, COOL)
    can = cur.copy(); can[k[ta]] = np.minimum(pre[k[ta]], 0.14)
    # truths on df rows
    lab, _, _ = impact_labels(fr)
    imp = np.full(len(df), np.nan); imp[k] = lab
    c = np.load(C.PROCESSED / "ufvs_layers79.npz")
    di = {d: i for i, d in enumerate(c["dates"].tolist())}
    ffg = np.full(len(df), np.nan)
    ok = np.isin(df.valid.values, list(di))
    ti = np.array([di[v] for v in df.valid.values[ok]])
    ffg[ok] = c["Z"][ti, 0, df.iy.values[ok], df.ix.values[ok]].astype(float)
    base = (df.day.values <= 3) & np.isfinite(cur) & (df.valid.values >= SAMPLE[0]) & (df.valid.values <= SAMPLE[1]) & np.isin(month, COOL)
    log(f"Candidate firing: Tier A regime rows (cool, Days 1-3) {int(ta.sum())}; rows whose category changes "
        f"{int(((cur[k] >= 0.15) != (can[k] >= 0.15))[ta].sum())} (Slight+ -> below), pre-rule >= .40 among them {int((pre[k] >= 0.40)[ta].sum())}")
    log("Limitation: sample A holds one cool season (Oct 2025 - Apr 2026, plus 1-4 Oct 2026); the block bootstrap below gives "
        "within-season variability only, not between-season variability. Durations are a planning guide, not a precise end date.")
    rng = np.random.default_rng(SEED)
    need = {}
    for rn in ("Tier A pooled",) + TIER_A:
        rm = base & (np.isin(reg, TIER_A) if rn == "Tier A pooled" else (reg == rn))
        log(f"\n==== {rn} ====")
        stats = {}
        for tn, y in (("impact", imp), ("FFG coverage", ffg)):
            m = rm & np.isfinite(y)
            b, nd, nb = blocks_of(df.valid.values[m])
            yy = y[m]
            T0, T1 = fit_v20.cat_table(cur, y, df, m), fit_v20.cat_table(can, y, df, m)
            # per-row errors in table order are aggregated per (day, valid); map valid -> block
            tb = lambda T: np.column_stack([np.bincount(blocks_of_index(T, df.valid.values[m]), weights=T[c_].to_numpy(), minlength=nb) for c_ in ("e", "ec")])
            E0, E1 = tb(T0), tb(T1)
            ev = np.bincount(b, weights=yy, minlength=nb)
            h0 = np.bincount(b, weights=yy * (cur[m] >= 0.15), minlength=nb)
            h1 = np.bincount(b, weights=yy * (can[m] >= 0.15), minlength=nb)
            evb = int((ev > 0).sum())
            log(f"{tn}: valid days {nd}, 14-day blocks {nb}, event-bearing blocks {evb}, events {int(yy.sum())}, Slight-level detections "
                f"current {int(h0.sum())} / candidate {int(h1.sum())}")
            obs = ((1 - E1[:, 0].sum() / E1[:, 1].sum()) - (1 - E0[:, 0].sum() / E0[:, 1].sum()), np.log(h1.sum() / h0.sum()) if h0.sum() else np.nan)
            pick = rng.integers(0, nb, (2000, nb))
            dB = (1 - E1[pick, 0].sum(1) / E1[pick, 1].sum(1)) - (1 - E0[pick, 0].sum(1) / E0[pick, 1].sum(1))
            with np.errstate(divide="ignore", invalid="ignore"):
                dP = np.log(h1[pick].sum(1) / h0[pick].sum(1))
            dP = np.where(np.isfinite(dP), dP, np.nan)
            log(f"   observed (exploratory, discovery data): delta fair BSS {obs[0]:+.5f} (P(< -0.002) {np.mean(dB < -M_BSS):.0%}); "
                f"POD ratio {np.exp(obs[1]):.3f} (P(< 0.95) {np.nanmean(dP < M_POD):.0%})")
            for kseas in (1, "20 blocks", 2, 3, 4):  # forecaster 2026-11-04: check the exact 20-block floor
                n = 20 if kseas == "20 blocks" else kseas * nb
                pk = rng.integers(0, nb, (NSIM, n))
                sB = (1 - E1[pk, 0].sum(1) / E1[pk, 1].sum(1)) - (1 - E0[pk, 0].sum(1) / E0[pk, 1].sum(1))
                with np.errstate(divide="ignore", invalid="ignore"):
                    sP = np.log(h1[pk].sum(1) / h0[pk].sum(1))
                sP = np.where(np.isfinite(sP), sP, np.nan)
                seB, seP = np.std(sB), np.nanstd(sP)
                devB, devP = sB - np.mean(sB), sP - np.nanmean(sP)
                row = []
                for sn, (dbs, ret) in SCEN.items():
                    failB = np.mean(dbs + devB <= -M_BSS - Z80 * seB)
                    failP = np.nanmean(np.log(ret) + devP <= M_POD - Z80 * seP)
                    row.append(f"{sn}: fail BSS {failB:.0%} / POD {failP:.0%}")
                    stats[(tn, kseas, sn)] = (failB, failP)
                log(f"   {kseas if isinstance(kseas, str) else str(kseas) + ' season(s)'} ({n} blocks): SE BSS {seB:.5f}, SE log POD {seP:.4f} | " + "; ".join(row))
        f20 = {tn: stats[(tn, "20 blocks", "material")] for tn in ("impact", "FFG coverage")}
        log(f"-> at the 20-block floor, P(fail | material): " + "; ".join(f"{tn} BSS {v[0]:.0%} / POD {v[1]:.0%}" for tn, v in f20.items()))
        ks = [ks_ for ks_ in (1, 2, 3, 4) if all(min(stats[(tn, ks_, "material")]) >= 0.80 for tn in ("impact", "FFG coverage"))]
        need[rn] = ks[0] if ks else None
        log(f"-> seasons needed for >= 80% failure of the material scenario on all four measures: {need[rn] if need[rn] else '> 4'}")
    log(f"\nWeakest region sets the duration: {need}")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def blocks_of_index(T, valid_all):
    """Block index for each (day, valid) row of a cat_table, using the 14-day blocks of the masked valid dates."""
    days = np.sort(np.unique(valid_all))
    pos = {d: i // 14 for i, d in enumerate(days)}
    return np.array([pos[v] for v in T.index.get_level_values("valid")])


if __name__ == "__main__":
    main()
