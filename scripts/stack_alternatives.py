"""Section 31: compare the frozen Stage B stack configuration (logistic C=1) with C=0.1, C=10 and a LightGBM stack,
for v1.2 inputs (Days 1-5, isotonic) and v2.0 2-run inputs (Days 1-3, capped map). Only `fit` changes; data, LOMO
folds, calibration and fair categorical scoring are the ones used in sections 17/25. The negative-subsample RNG is
reset before every candidate so all candidates see identical training rows (paired comparison).
    V2A_TAG=2run python -m scripts.stack_alternatives      -> output/stack_alternatives.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")

import numpy as np
from sklearn.linear_model import LogisticRegression

from ero import config as C
from scripts import fit_v12, fit_v20
from scripts.fit_v12_addons import addon_matrix, bss, p_worse

LGB_PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=15, min_data_in_leaf=2000, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=0, num_threads=3)
OUT = C.OUTPUT / "stack_alternatives.txt"


def _sample(y):
    rng = fit_v12.rng
    neg = np.where(y == 0)[0]
    n = min(len(neg), 500_000)
    keep = np.concatenate([np.where(y == 1)[0], rng.choice(neg, size=n, replace=False)])
    return keep, np.where(y[keep] == 1, 1.0, len(neg) / n)


def lr_fit(c):
    def f(X, y):
        keep, w = _sample(y)
        return LogisticRegression(C=c, max_iter=1000).fit(X[keep], y[keep], sample_weight=w)
    return f


class _LGB:
    def __init__(self, b):
        self.b = b

    def predict_proba(self, X):
        p = self.b.predict(X)
        return np.column_stack([1 - p, p])


def lgb_fit(X, y):
    import lightgbm as lgb
    keep, w = _sample(y)
    return _LGB(lgb.train(LGB_PARAMS, lgb.Dataset(X[keep], y[keep].astype(np.float32), weight=w), 300))


CANDS = {"frozen (LR C=1)": lr_fit(1.0), "LR C=0.1": lr_fit(0.1), "LR C=10": lr_fit(10.0), "LightGBM": lgb_fit}


def log(s):
    print(s, flush=True)
    with open(OUT, "a", encoding="utf-8") as fh:
        fh.write(s + "\n")


def run(name, X, y, df, days, capped):
    res = {}
    for cand, f in CANDS.items():
        fit_v12.rng = np.random.default_rng(0)
        fit_v20.fit = f
        P = np.full(len(df), np.nan)
        FP, HP = np.zeros(len(df), bool), np.zeros(len(df), bool)
        for day in days:
            p, fp, hp, _ = fit_v20.preds(X, y, df, day, capped)
            m = (df.day == day).to_numpy()
            P[m] = p[m]; FP |= fp; HP |= hp
        res[cand] = (fit_v20.cat_table(P, y, df, FP), fit_v20.cat_table(P, y, df, HP))
        log(f"{name} {cand}: fit LOMO " + ", ".join(f"D{d} {bss(res[cand][0].xs(d, level='day')):.4f}" for d in days)
            + " | held-back " + ", ".join(f"D{d} {bss(res[cand][1].xs(d, level='day')):.4f}" for d in days))
    base = res["frozen (LR C=1)"]
    groups = [(1, 2, 3)] + ([(4, 5)] if max(days) >= 5 else [])
    for cand, (T, H) in res.items():
        if cand.startswith("frozen"):
            continue
        for g in groups:
            sel = lambda t: t[t.index.get_level_values("day").isin(g)]
            tb, tc, hb, hc = sel(base[0]), sel(T), sel(base[1]), sel(H)
            gain = bss(tc) - bss(tb)
            pb = 1 - p_worse(tc, tb)
            worse = [d for d in g if bss(tb.xs(d, level="day")) - bss(tc.xs(d, level="day")) > 0.001
                     and p_worse(tc.xs(d, level="day", drop_level=False), tb.xs(d, level="day", drop_level=False)) >= 0.8]
            held_ok = bss(hc) >= bss(hb)
            finding = gain >= 0.002 and pb >= 0.9 and not worse and held_ok
            log(f"   {name} {cand} Days {g}: fit LOMO {bss(tb):.4f} -> {bss(tc):.4f} (gain {gain:+.4f}, P(better) {pb:.0%}); "
                f"leads worse {worse or 'none'}; held-back {bss(hb):.4f} -> {bss(hc):.4f} -> "
                f"{'FINDING' if finding else 'no finding (frozen choice stands)'}")


def main():
    OUT.write_text("Section 31 stack alternatives (VALIDATION.md)\n", encoding="utf-8")
    df, Xc = fit_v12.load("v10")
    y = df.label.to_numpy().astype(float)
    A, _, _ = addon_matrix(df)
    X12 = np.hstack([Xc, A])
    log(f"rows {len(df):,}; v1.2 features {X12.shape[1]}")
    run("v1.2", X12, y, df, (1, 2, 3, 4, 5), False)
    X20 = np.hstack([X12, fit_v20.v20_matrix(df)])
    log(f"v2.0 (2-run) features {X20.shape[1]}")
    run("v2.0", X20, y, df, (1, 2, 3), True)
    log("== DONE stack alternatives")


if __name__ == "__main__":
    main()
