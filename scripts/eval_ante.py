"""Score the forecast-antecedent experiment against v1.0 under the rules in VALIDATION.md section 10.

new = 0.5 v2 (unchanged) + 0.5 v3_ante;  old = v1.0 = 0.5 v2 + 0.5 v3.  2025 forward test, Days 2-3, both truths.
Rules: (1) BSS better at each lead, P >= 90% (14-day blocks), both truths; (2) better in >= 8 of 12 months;
(3) on the 20% of days where GEFS's earlier-day QPF was most wrong, P(worse) < 70%; (4) list + map the 10 worst days.
"""
import datetime as dt

import numpy as np
import pandas as pd

from ero import config as C, gefs, grid, stage4, verify
from ero.features3 import _to_grid

K = ["init", "day", "iy", "ix"]
OUT = C.OUTPUT / "ante_eval"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(0)


def load():
    old = pd.read_parquet(C.PROCESSED / "v3" / "blend_clean_pred.parquet")
    v2 = pd.read_parquet(C.PROCESSED / "v3" / "v2_forward_2024cal_pred.parquet", columns=K + ["prob"])
    v3 = pd.read_parquet(C.PROCESSED / "v3_ante" / "test_pred.parquet", columns=K + ["prob"])
    new = v2.merge(v3, on=K, suffixes=("_2", "_3"))
    new["prob_new"] = 0.5 * new.prob_2 + 0.5 * new.prob_3
    df = old.merge(new[K + ["prob_new"]], on=K)
    assert len(df) == len(old), f"row mismatch {len(df)} vs {len(old)}"
    df = df[(df.wpc_cat >= 0) & (df.day >= 2)].copy()
    df["p_old"] = verify.smooth_oof(df)
    df["p_new"] = verify.smooth_oof(df.assign(prob=df.prob_new))
    return df


def gefs_qpf_error(init_int, day):
    """Domain-mean absolute error (mm) of GEFS ensemble-mean QPF on the outlook's earlier days vs Stage IV (land)."""
    init = dt.datetime.strptime(str(init_int), "%Y%m%d")
    c = gefs.load_cycle(init, ext=False)
    fh = list(c["fhrs"])
    land = grid.land_mask()
    err = []
    for d in range(1, day):
        ii = [fh.index(f) for f in C.day_fhrs(d)]
        fc = np.nan_to_num(c["mem_apcp"][:, ii].astype(np.float32)).sum(1).mean(0)
        x = stage4.load_day((init + dt.timedelta(days=d - 1)).date())
        if x is None:
            return np.nan
        ob = _to_grid(x[0])[0]
        ok = land & np.isfinite(ob)
        err.append(np.abs(fc - ob)[ok].mean())
    return float(np.mean(err))


def bss(t, col):
    return 1 - t[col].sum() / t.e_c.sum()


def boot(per, a, b, blocks=14, n=1000):
    days = per.index.to_numpy()
    bl = [days[i:i + blocks] for i in range(0, len(days), blocks)]
    w = 0
    for _ in range(n):
        s = per.loc[np.concatenate([bl[i] for i in rng.integers(0, len(bl), len(bl))])]
        w += bss(s, a) > bss(s, b)
    return w / n


def main():
    base = load()
    print(f"rows {len(base):,}")
    errs = {}
    lines = ["# Forecast-antecedent experiment vs v1.0 (2025 forward test)\n"]
    verdict = {}
    for truth, f in (("full UFVS", "ufvs_v2.npz"), ("FFG only", "ufvs_ffg.npz")):
        z = np.load(C.PROCESSED / f)
        U = dict(zip(z["dates"].tolist(), z["obs"].astype(bool)))
        df = base[base.valid.isin(list(U))].copy()
        lab = np.empty(len(df), np.int8)
        for v, idx in df.groupby("valid").indices.items():
            lab[idx] = U[v][df.iy.values[idx], df.ix.values[idx]]
        df["label"] = lab
        df["clim"] = verify._climatology(df)
        y = df.label.astype(float)
        df["e_old"], df["e_new"], df["e_c"] = (df.p_old - y) ** 2, (df.p_new - y) ** 2, (df.clim - y) ** 2
        lines.append(f"\n## Truth: {truth}\n")
        for day in (2, 3):
            per = df[df.day == day].groupby(["valid", "init"])[["e_old", "e_new", "e_c"]].sum().reset_index("init")
            p_better = boot(per, "e_new", "e_old")
            per["month"] = per.index // 100 % 100
            mon = per.groupby("month").apply(lambda t: bss(t, "e_new") > bss(t, "e_old"))
            for init in per.init.unique():
                if (init, day) not in errs:
                    errs[(init, day)] = gefs_qpf_error(init, day)
            per["qpf_err"] = [errs[(i, day)] for i in per.init]
            bad = per[per.qpf_err >= per.qpf_err.quantile(0.8)]
            p_worse_bad = 1 - boot(bad, "e_new", "e_old")
            per["diff"] = (per.e_new - per.e_old) / per.e_c.mean()
            r1, r2, r3 = p_better >= 0.9, mon.sum() >= 8, p_worse_bad < 0.7
            verdict[(truth, day)] = r1 and r2 and r3
            lines.append(f"**Day {day}:** BSS v1.0 {bss(per, 'e_old'):.4f} -> new {bss(per, 'e_new'):.4f} "
                         f"(P better {p_better:.0%}; rule 1 {'PASS' if r1 else 'FAIL'}); months better "
                         f"{mon.sum()}/{len(mon)} (rule 2 {'PASS' if r2 else 'FAIL'}); bad-GEFS-QPF days "
                         f"(n={len(bad)}, mean abs err >= {per.qpf_err.quantile(0.8):.1f} mm): BSS "
                         f"{bss(bad, 'e_old'):.4f} -> {bss(bad, 'e_new'):.4f}, P worse {p_worse_bad:.0%} "
                         f"(rule 3 {'PASS' if r3 else 'FAIL'})\n")
            if truth == "full UFVS":
                worst = per.sort_values("diff", ascending=False).head(10)
                lines.append(f"\n10 days it hurt most (Day {day}): " + ", ".join(
                    f"{v} ({d:+.2f})" for v, d in zip(worst.index, worst["diff"])) + "\n")
                worst[["init", "qpf_err", "diff"]].to_csv(OUT / f"worst_day{day}.csv")
            print(lines[-1] if truth != "full UFVS" else lines[-2], flush=True)
    ok = all(verdict.values())
    lines.append(f"\n## Verdict: {'ADOPT (rules 1-3 pass at both leads under both truths; rule 4 = review maps)' if ok else 'DO NOT ADOPT as is'}\n")
    lines.append("\n" + "\n".join(f"- {t}, Day {d}: {'pass' if v else 'fail'}" for (t, d), v in verdict.items()) + "\n")
    (OUT / "ante_eval.md").write_text("".join(lines), encoding="utf-8")
    print("".join(lines[-2:]))


if __name__ == "__main__":
    main()
