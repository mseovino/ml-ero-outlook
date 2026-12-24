import sys, os
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    import numpy as np
    from scripts import recursive_stack as R, fit_v12, fit_v20, hfa
    from scripts.stack_alternatives import lr_fit
    df, X, y, ok = R.design("v10")
    fit_v20.fit = lr_fit(1.0)
    Xp = X.copy(); Xp[:, -2:] = Xp[:, -2:].astype(np.float64) + 3e-8  # the size of the float32 / float64 product difference
    for d in (1, 2, 3):
        m = (df.day == d).to_numpy() & ok
        out = []
        for M in (X, Xp):
            fit_v12.rng = np.random.default_rng(0)
            out.append(fit_v20.preds(M, y, df, d, True)[0][m])
        dd = np.abs(out[0] - out[1])
        flips = sum(int(((out[0] >= t) != (out[1] >= t)).sum()) for t in (.05, .15, .40))
        print(f"day {d}: rows {m.sum():,}; |diff| > 0.001 {np.mean(dd > 1e-3):.3%}, > 0.01 {np.mean(dd > .01):.3%}, > 0.05 {np.mean(dd > .05):.4%}; max {dd.max():.3f}; category flips {flips:,}; "
              f"where diff > 0.05: p in [{out[0][dd > .05].min() if (dd > .05).any() else 0:.2f}, {out[0][dd > .05].max() if (dd > .05).any() else 0:.2f}]", flush=True)
