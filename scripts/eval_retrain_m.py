"""Score the v1.0m retrain against the current models under VALIDATION.md section 16 (fair categorical format).

new = 0.5 v2_forward_d15m + 0.5 v3_d15m (Days 1-5); current = v1.0 blend (Days 1-3) and the Days 1-5 blend (Days 4-5).
2025 forward test; truths: masked full UFVS and masked FFG-only (both with recovered days).
"""
import numpy as np
import pandas as pd

from ero import config as C, verify

K = ["init", "day", "iy", "ix"]
THR = np.array([0.05, 0.15, 0.40, 0.70])
rng = np.random.default_rng(0)


def load_new():
    a = pd.read_parquet(C.PROCESSED / "v3" / "v2_forward_d15m_pred.parquet", columns=K + ["prob"])
    b = pd.read_parquet(C.PROCESSED / "v3_d15m" / "test_pred.parquet", columns=K + ["valid", "wpc_cat", "prob"])
    m = b.merge(a, on=K, suffixes=("_3", "_2"))
    m["prob"] = 0.5 * m.prob_2 + 0.5 * m.prob_3
    return m[K + ["valid", "wpc_cat", "prob"]]


def load_old():
    a = pd.read_parquet(C.PROCESSED / "v3" / "blend_clean_pred.parquet", columns=K + ["valid", "wpc_cat", "prob"])
    b = pd.read_parquet(C.PROCESSED / "v3_d15" / "blend_pred.parquet", columns=K + ["valid", "wpc_cat", "prob"])
    return pd.concat([a[a.day <= 3], b[b.day >= 4]], ignore_index=True)


def cat_errors(df, U):
    df = df[(df.wpc_cat >= 0) & df.valid.isin(list(U))].copy()
    df["p"] = verify.smooth_oof(df)
    lab = np.empty(len(df), np.int8)
    for v, idx in df.groupby("valid").indices.items():
        lab[idx] = U[v][df.iy.values[idx], df.ix.values[idx]]
    df["label"] = lab
    df["clim"] = verify._climatology(df)
    df["cat"] = np.searchsorted(THR, df.p.to_numpy(), side="right")
    y = df.label.astype(float)
    df["e"] = (df.groupby(["day", "cat"]).label.transform("mean") - y) ** 2
    df["e_c"] = (df.clim - y) ** 2
    return df.groupby(["day", "valid"])[["e", "e_c"]].sum()


def main():
    new, old = load_new(), load_old()
    keys = set(map(tuple, new[K].values.tolist()))
    print(f"new rows {len(new):,}, old rows {len(old):,}", flush=True)
    lines, ok = [], True
    for tname, f in (("masked full UFVS", "ufvs_v2_masked.npz"), ("masked FFG only", "ufvs_ffg_masked.npz")):
        z = np.load(C.PROCESSED / f)
        U = dict(zip(z["dates"].tolist(), z["obs"].astype(bool)))
        en, eo = cat_errors(new, U), cat_errors(old, U)
        j = en.join(eo, lsuffix="_new", rsuffix="_old", how="inner")
        means = {"new": [], "old": []}
        for day, g in j.groupby(level="day"):
            g = g.droplevel("day")
            bn, bo = 1 - g.e_new.sum() / g.e_c_new.sum(), 1 - g.e_old.sum() / g.e_c_old.sum()
            days = g.index.to_numpy()
            bl = [days[i:i + 14] for i in range(0, len(days), 14)]
            worse = np.mean([(lambda s: (1 - s.e_new.sum() / s.e_c_new.sum()) < (1 - s.e_old.sum() / s.e_c_old.sum()))(
                g.loc[np.concatenate([bl[i] for i in rng.integers(0, len(bl), len(bl))])]) for _ in range(1000)])
            fail = (bo - bn) > 0.002 and worse >= 0.9
            ok &= not fail
            means["new"].append(bn); means["old"].append(bo)
            lines.append(f"{tname} Day {day}: current {bo:.4f} -> retrain {bn:.4f}  P(worse) {worse:.0%}"
                         + ("  ** FAILS rule 1" if fail else ""))
        mn, mo = np.mean(means["new"]), np.mean(means["old"])
        ok &= mn >= mo
        lines.append(f"{tname} mean Days 1-5: current {mo:.4f} -> retrain {mn:.4f}" + ("  ** FAILS rule 2" if mn < mo else ""))
    lines.append("VERDICT: " + ("ADOPT (not worse under both truths)" if ok else "DO NOT ADOPT yet"))
    text = "\n".join(lines)
    print(text)
    (C.OUTPUT / "retrain_m_eval.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
