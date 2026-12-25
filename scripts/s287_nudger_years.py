"""Section 287: a reduced twin of the summer impact adjustment (152 / 155 / 204) on Jun-Sep 2022-2024 (VALIDATION.md 287).
    V2A_TAG=2run python -m scripts.s287_nudger_years inputs        -> data/processed/s287/{dry,hrrr}.npz
    V2A_TAG=2run python -m scripts.s287_nudger_years fit LEAD       -> data/processed/s287/p{lead}.npz (three leads side by side)
    V2A_TAG=2run python -m scripts.s287_nudger_years check LEAD     -> data/processed/s287/c{lead}.npz (2025-26, leave one month out)
    V2A_TAG=2run python -m scripts.s287_nudger_years score          -> output/s287.txt
Section 288: `old LEAD` (the twin fitted before July 2025), `score 288` -> output/s288.txt"""
import os
import sys

os.environ.setdefault("V2A_TAG", "2run")
import datetime as dt
import json

import numpy as np

from ero import config as C
from scripts.s200_score import IX, IY, L
from scripts.s283_five_years import base

D = C.PROCESSED / "s287"
N, WARM, LINE = int(L.sum()), (6, 7, 8, 9), {1: .40, 2: .35, 3: .30}
day = lambda v, k=0: dt.datetime.strptime(str(v), "%Y%m%d") + dt.timedelta(days=k)
num = lambda t: int(f"{t:%Y%m%d}")
sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))
lgt = lambda p: np.log(np.clip(p, 1e-3, .999) / (1 - np.clip(p, 1e-3, .999)))


def _peaks(f):
    v = int(f.stem[-8:])
    with np.load(f) as z:
        if f"{v}00_max" not in z.files:
            return v, None
        m, x = (np.nan_to_num(z[f"{v}00_{k}"].astype(np.float32)) for k in ("mean", "max"))
    c = np.cumsum(np.concatenate([np.zeros((1,) + m.shape[1:], np.float32), m]), 0)
    return v, np.stack([m.sum(0)[IY, IX], x.max(0)[IY, IX], (c[3:] - c[:-3]).max(0)[IY, IX]]).astype(np.float32)


def inputs():
    from concurrent.futures import ProcessPoolExecutor
    from scripts.build_dryness import Dryness
    D.mkdir(exist_ok=True)
    K = Dryness()                                                     # reads the daily rain file, writes nothing
    V = [num(dt.datetime(2021, 8, 29) + dt.timedelta(days=i)) for i in range(1860)]
    np.savez(D / "dry.npz", v=np.array(V), d30=np.stack([np.nan_to_num(K.grids(day(v).date())["d30"])[IY, IX] for v in V]).astype(np.float32))
    with ProcessPoolExecutor(4) as ex:
        o = [r for r in ex.map(_peaks, sorted((C.PROCESSED / "hrrr").glob("hrrr_d1_*.npz")), chunksize=40) if r[1] is not None]
    np.savez(D / "hrrr.npz", v=np.array([v for v, _ in o]), x=np.stack([x for _, x in o]))
    print(f"dryness {V[0]}..{V[-1]}; HRRR {len(o)} days {o[0][0]}..{o[-1][0]}")


def labels():
    """{valid: (old, clean)} impact labels on land; before 2025-07-02 only clean."""
    from scripts import s114_scorecard as S
    from scripts.s157_imp_intensity import cleaned_truth
    F, fl = np.load(C.PROCESSED / "ffw_truth.npz"), np.load(C.PROCESSED / "s200" / "flash.npz")
    o, obs = {}, F["obs"]
    for i, v in enumerate(F["dates"].tolist()):
        o[v] = (None, (obs[i].astype(bool) | (fl[str(v)].astype(bool) if str(v) in fl.files else False))[IY, IX])
    dates, T, _ = S.load_truth()
    K = cleaned_truth(dates, T)
    for i, v in enumerate(dates):
        o[v] = (T["I"][i].astype(bool)[IY, IX], K["I"][i].astype(bool)[IY, IX])
    return o


class Data:
    """Rows of one lead: every land box of every day for the calibration (rows with forecast rain, an eighth of the others with weight 8), and the rain rows for the trees."""

    def __init__(self, d):
        m = json.loads((C.MODELS / "impact_overlay.json").read_text())
        reg, fac = np.array(m["cell_region"], object).reshape(L.shape)[IY, IX], np.array(m["cell_factor"], float).reshape(L.shape)[IY, IX]
        urb = np.load(C.PROCESSED / "urban_frac.npz")["u_frac_n3"][IY, IX]
        B, Y, z = base(d), labels(), np.load(D / "dry.npz")
        dry, t = dict(zip(z["v"].tolist(), z["d30"])), np.load(C.PROCESSED / "s283" / f"x_{d}.npz")
        self.V = np.array([v for v in sorted(B) if v in Y and num(day(v, 1 - d)) in dry and v <= 20260930])
        at = np.full(20270000 - 20210000, -1)
        at[self.V - 20210000] = np.arange(len(self.V))
        self.P = np.stack([B[v] for v in self.V.tolist()]).astype(np.float32)
        self.dry = np.stack([dry[num(day(v, 1 - d))] for v in self.V.tolist()])
        self.clean = np.stack([Y[v][1] for v in self.V.tolist()])
        self.old = np.stack([Y[v][0] if Y[v][0] is not None else np.zeros(N, bool) for v in self.V.tolist()])
        tv, ti, k = t["v"], t["i"], None
        k = at[tv - 20210000] >= 0
        self.r, self.c = at[tv[k] - 20210000], ti[k]
        X = [t["X"][k].astype(np.float32)]
        if d == 1:
            h = np.load(D / "hrrr.npz")
            j = np.full(len(self.V), -1)
            for n, v in enumerate(h["v"].tolist()):
                if at[v - 20210000] >= 0:
                    j[at[v - 20210000]] = n
            x = h["x"][j[self.r], :, self.c]
            x[j[self.r] < 0] = np.nan
            X.append(x)
        self.X, self.reg, self.fac, self.urb = np.column_stack(X), np.unique(reg.astype(str), return_inverse=True)[1], fac, urb
        self.mon, self.warm = self.V // 100, np.isin(self.V // 100 % 100, WARM)
        row = np.zeros(self.P.shape, bool)
        row[self.r, self.c] = True
        g = np.random.default_rng(0).random(self.P.shape) < 1 / 8
        self.sr, self.sc = np.where(row | g)
        self.w = np.where(row[self.sr, self.sc], 1., 8.)

    def lin(self, r, c):
        s = self.reg[c] * 2 + self.warm[r]
        return np.column_stack([lgt(self.P[r, c]), self.urb[c], self.dry[r, c], self.fac[c], (s[:, None] == np.arange(12)).astype(np.float32)]).astype(np.float32)

    def arm(self, y, tr, te, cap, seeds=(0, 1, 2)):
        """tr / te: day masks. Returns calibration only and calibration + trees on the test days (days x boxes)."""
        import lightgbm as lgb
        from sklearn.linear_model import LogisticRegression
        from scripts.s115_overlay import iso_fit
        from scripts.s152_stage2 import PARAMS

        def cal(t):
            k = t[self.sr]
            m = LogisticRegression(C=1.0, max_iter=300).fit(self.lin(self.sr[k], self.sc[k]), y[self.sr[k], self.sc[k]], sample_weight=self.w[k])
            return m, k
        from sklearn.isotonic import IsotonicRegression
        m, k = cal(tr)
        iso = IsotonicRegression(out_of_bounds="clip").fit(sig(m.decision_function(self.lin(self.sr[k], self.sc[k]))), y[self.sr[k], self.sc[k]], sample_weight=self.w[k])
        T = np.flatnonzero(te)
        rr, cc = np.repeat(T, N), np.tile(np.arange(N), len(T))
        B = iso.predict(sig(m.decision_function(self.lin(rr, cc)))).reshape(len(T), N).astype(np.float32)
        ms = np.unique(self.mon[tr])
        vm = ms[2::6] if len(ms) < 20 else ms[4::8]
        va = tr & np.isin(self.mon, vm)
        mi, _ = cal(tr & ~va)
        f = lambda z, q: np.column_stack([z, lgt(self.P[self.r[q], self.c[q]]), self.P[self.r[q], self.c[q]], self.urb[self.c[q]], self.dry[self.r[q], self.c[q]], self.fac[self.c[q]], ~self.warm[self.r[q]], self.X[q]]).astype(np.float32)
        G = {}
        for n, t, mo in (("fi", tr & ~va, mi), ("va", va, mi), ("tr", tr, m), ("te", te, m)):
            q = np.flatnonzero(t[self.r])
            z = mo.decision_function(self.lin(self.r[q], self.c[q]))
            G[n] = f(z, q), z, y[self.r[q], self.c[q]], q
        out, rounds = [], []
        for s in seeds:
            p = {**PARAMS, "seed": s, "num_threads": 4, "min_data_in_leaf": 600}
            ds = lgb.Dataset(G["fi"][0], G["fi"][2], init_score=G["fi"][1])
            b = lgb.train(p, ds, cap, valid_sets=[lgb.Dataset(G["va"][0], G["va"][2], init_score=G["va"][1], reference=ds)], callbacks=[lgb.early_stopping(25, verbose=False)])
            n = max(int(b.best_iteration), 1)
            b = lgb.train(p, lgb.Dataset(G["tr"][0], G["tr"][2], init_score=G["tr"][1]), n)
            q = lambda g: sig(g[1] + b.predict(g[0], raw_score=True, num_threads=4))
            out.append(iso_fit(q(G["tr"]), G["tr"][2]).predict(q(G["te"])))
            rounds.append(n)
        A, pos = B.copy(), np.full(len(self.V), -1)
        pos[T] = np.arange(len(T))
        A[pos[self.r[G["te"][3]]], self.c[G["te"][3]]] = np.mean(out, 0)
        return B, A, rounds


def fit(d):
    Q, y = Data(d), None
    own, te = Q.V >= 20250702, Q.warm & (Q.V < 20250101) & (Q.V > 20220101)
    print(f"Day {d}: {len(Q.V)} days {Q.V[0]}..{Q.V[-1]}, {own.sum()} for the own fit, {te.sum()} test days, {len(Q.r)} rain rows, summer impact boxes a day {Q.clean[te].sum(1).mean():.0f} (test), {Q.clean[own & Q.warm].sum(1).mean():.0f} (own)", flush=True)
    o = {"v": Q.V[te]}
    _, o["OLD"], n = Q.arm(Q.old, own, te, 200)
    print(f"Day {d} OLD trees {n}", flush=True)
    o["BC"], o["NEW6"], n = Q.arm(Q.clean, own, te, 600)
    print(f"Day {d} NEW6 trees {n}", flush=True)
    for y in (2022, 2023, 2024):
        t = te & (Q.V // 10000 == y)
        b, a, n = Q.arm(Q.clean, Q.V // 10000 != y, t, 600)
        o.setdefault("MC", []).append(b)
        o.setdefault("MORE", []).append(a)
        print(f"Day {d} MORE without {y}: trees {n}", flush=True)
    np.savez(D / f"p{d}.npz", **{k: np.concatenate(x) if isinstance(x, list) else x for k, x in o.items()})


def check(d):
    Q = Data(d)
    own, o = Q.V >= 20250702, {"v": [], "BC": [], "NEW6": []}
    for m in np.unique(Q.mon[own & Q.warm]):
        t = own & (Q.mon == m)
        b, a, n = Q.arm(Q.clean, own & ~t, t, 600, seeds=(0,))
        for k, x in (("v", Q.V[t]), ("BC", b), ("NEW6", a)):
            o[k].append(x)
        print(f"Day {d} {m}: trees {n}", flush=True)
    np.savez(D / f"c{d}.npz", **{k: np.concatenate(x) for k, x in o.items()})


def old_summers(d):
    """Section 288: the twin fitted on valid 2021-09..2025-06, its adjustment (log-odds) on Jun-Sep 2025-26."""
    Q = Data(d)
    t = Q.warm & (Q.V >= 20250702)
    b, a, n = Q.arm(Q.clean, Q.V <= 20250630, t, 600)
    print(f"Day {d}: trees {n}, {(Q.V <= 20250630).sum()} days for the fit, {t.sum()} test days", flush=True)
    np.savez(D / f"o{d}.npz", v=Q.V[t], D=(lgt(a) - lgt(b)).astype(np.float32))


def score():
    from scripts.s200_score import truth
    from scripts.s253_ne_moderates import full_truth
    P, W, out = full_truth(), truth()[2], []
    csi = lambda c: c[..., 0] / np.maximum(c[..., 1] + c[..., 2] - c[..., 0], 1)

    def run(Z, arms):
        """{arm: counts [week, lead, (Slight+, Moderate+, Slight+ vs warnings), 3]} at the PP number of boxes, weeks, and the share drawn at the own lines."""
        R, wk, big = {a: {} for a in arms}, None, {}
        for d, z in Z.items():
            v = [int(x) for x in z["v"]]
            k = [i for i, x in enumerate(v) if x in P and x in W]
            pp, w = np.stack([P[v[i]][IY, IX] for i in k]), np.stack([W[v[i]][IY, IX].astype(bool) for i in k])
            for a in arms:
                x = z[a][k]
                for j, (c, t) in enumerate(((2, .15), (3, LINE[d]))):
                    n = int((pp >= c).sum())
                    top = np.zeros(x.size, bool)
                    top[np.argsort(-x.ravel(), kind="stable")[:n]] = True
                    top = top.reshape(x.shape)
                    big[a, d, c] = (x >= t).sum() / n
                    for i, q in enumerate(k):
                        s = R[a].setdefault(v[q], np.zeros((3, 3, 3)))
                        y = pp[i] >= c
                        s[d - 1, j] += (top[i] & y).sum(), top[i].sum(), y.sum()
                        if c == 2:
                            s[d - 1, 2] += (top[i] & w[i]).sum(), top[i].sum(), w[i].sum()
        return R, big

    tot = lambda c: csi(c)[..., :2].sum((-1, -2))
    war = lambda c: csi(c)[..., 2].sum(-1)

    def pbetter(R, a, b):
        V = sorted(R[a])
        g = np.unique([day(v).toordinal() // 7 for v in V], return_inverse=True)[1]
        S = {q: np.stack([sum(R[q][v] for v, h in zip(V, g) if h == j) for j in range(g.max() + 1)]) for q in (a, b)}
        i = np.random.default_rng(0).integers(0, g.max() + 1, (4000, g.max() + 1))
        return float((tot(S[a][i].sum(1)) > tot(S[b][i].sum(1))).mean())

    show = lambda c: " | ".join(f"Day {d + 1} Slight+ {csi(c)[d, 0]:.3f} Moderate+ {csi(c)[d, 1]:.3f} warnings {csi(c)[d, 2]:.3f}" for d in range(3)) + f" | sum {tot(c):.3f}, warnings {war(c):.3f}"
    # the twin against the real one, Jun-Sep 2025-26
    twin, real = {d: np.load(D / f"c{d}.npz") for d in (1, 2, 3)}, {}
    for d in (1, 2, 3):
        z = np.load(C.PROCESSED / "s204" / f"d{d}.npz")
        pos = np.full(L.size, -1)
        pos[np.flatnonzero(L.ravel())] = np.arange(N)
        m = np.isfinite(z["BC_p"])
        u, i = np.unique(z["v"][m], return_inverse=True)
        o = {"v": u}
        for a in ("BC", "NEW6", "OLD"):
            g = np.zeros((len(u), N), np.float32)
            g[i, pos[z["cell"][m]]] = z[f"{a}_p"][m]
            o[a] = g
        both = np.intersect1d(u, twin[d]["v"])
        real[d] = {k: x[np.isin(u, both)] for k, x in o.items()}
        twin[d] = {k: twin[d][k][np.isin(twin[d]["v"], both)] for k in ("v", "BC", "NEW6")}
    g = {}
    for n, Z in (("real", real), ("twin", twin)):
        R, _ = run(Z, ("BC", "NEW6"))
        T = {a: sum(R[a].values()) for a in R}
        g[n] = tot(T["NEW6"]) - tot(T["BC"])
        out += [f"{n}, Jun-Sep 2025-26 ({len(R['BC'])} days), {a}: {show(T[a])}" for a in T]
    if "288" in sys.argv:
        out = []
        for d in (1, 2, 3):
            z, x = np.load(D / f"o{d}.npz"), real[d]
            i = np.array([np.flatnonzero(z["v"] == v)[0] if (z["v"] == v).any() else -1 for v in x["v"]])
            real[d] = x = {k: a[i >= 0] for k, a in x.items()}
            x["T1"] = sig(lgt(x["BC"]) + z["D"][i[i >= 0]])
            x["T2"] = sig((lgt(x["NEW6"]) + lgt(x["T1"])) / 2)
        arms = ("BC", "OLD", "NEW6", "T1", "T2")
        R, big = run(real, arms)
        T, yr = {a: sum(R[a].values()) for a in arms}, (2025, 2026)
        Y = {(a, y): tot(sum(x for v, x in R[a].items() if v // 10000 == y)) for a in arms for y in yr}
        out.append(f"Jun-Sep 2025-26, {len(R['BC'])} days, as many boxes as PP")
        out += [f"{a:4s} {show(T[a])}; 2025 {Y[a, 2025]:.3f}, 2026 {Y[a, 2026]:.3f}" for a in arms]
        out += [f"{a:4s} boxes at its own lines, share of PP: " + " | ".join(f"Day {d} Slight+ {big[a, d, 2]:.2f} Moderate+ {big[a, d, 3]:.2f}" for d in (1, 2, 3)) for a in arms]
        c = {a: csi(T[a]) for a in arms}
        for a in ("T1", "T2"):
            p = pbetter(R, a, "NEW6")
            m = [tot(T[a]) >= tot(T["NEW6"]) + .01, p >= .95, all(Y[a, y] > Y["NEW6", y] for y in yr), (c[a][:, 0] >= c["NEW6"][:, 0] - .005).all(), (c[a][:, 1] >= c["NEW6"][:, 1] - .01).all(), war(T[a]) >= war(T["NEW6"]) - .005]
            out.append(f"{a} over NEW6 {tot(T[a]) - tot(T['NEW6']):+.3f}, P(better) {p:.0%}: {[bool(x) for x in m]} -> {'information' if a == 'T1' else 'PASS' if all(m) else 'FAIL'}")
        print("\n".join(out))
        (C.OUTPUT / "s288.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
        return
    ok = g["real"] > 0 and g["twin"] >= g["real"] / 2
    out.append(f"gain in the sum: real {g['real']:+.3f}, twin {g['twin']:+.3f} -> twin {'good enough' if ok else 'NOT good enough: what follows is information only'}")
    arms = ("BC", "OLD", "NEW6", "MC", "MORE")
    R, big = run({d: np.load(D / f"p{d}.npz") for d in (1, 2, 3)}, arms)
    T = {a: sum(R[a].values()) for a in arms}
    Y = {(a, y): sum(x for v, x in R[a].items() if v // 10000 == y) for a in arms for y in (2022, 2023, 2024)}
    out.append(f"Jun-Sep 2022-2024, {len(R['BC'])} days, as many boxes as PP")
    out += [f"{a:4s} {show(T[a])}; by summer " + " / ".join(f"{tot(Y[a, y]):.3f}" for y in (2022, 2023, 2024)) for a in arms]
    out += [f"{a:4s} boxes at its own lines, share of PP: " + " | ".join(f"Day {d} Slight+ {big[a, d, 2]:.2f} Moderate+ {big[a, d, 3]:.2f}" for d in (1, 2, 3)) for a in arms]
    s = {a: tot(T[a]) for a in arms}
    c = {a: csi(T[a]) for a in arms}
    p1, p3, pm = pbetter(R, "NEW6", "BC"), pbetter(R, "MORE", "NEW6"), pbetter(R, "MORE", "BC")
    m1 = [all(tot(Y["NEW6", y]) > tot(Y["BC", y]) for y in (2022, 2023, 2024)), p1 >= .95, war(T["NEW6"]) >= war(T["BC"]) - .005]
    m2 = [bool((c["NEW6"][:, 0] >= c["OLD"][:, 0] - .005).all()), bool((c["NEW6"][:, 1] >= c["OLD"][:, 1] - .01).all()), s["NEW6"] >= s["OLD"] - .005, war(T["NEW6"]) >= war(T["OLD"]) - .005]
    m3 = [s["MORE"] >= s["NEW6"] + .01, p3 >= .95, sum(tot(Y["MORE", y]) > tot(Y["NEW6", y]) for y in (2022, 2023, 2024)) >= 2]
    out.append(f"1 NEW6 over BC {s['NEW6'] - s['BC']:+.3f}, P(better) {p1:.0%}: {[bool(x) for x in m1]} -> {'met' if all(m1) else 'NOT met'}")
    out.append(f"2 NEW6 against OLD {s['NEW6'] - s['OLD']:+.3f}: {[bool(x) for x in m2]} -> {'met' if all(m2) else 'NOT met'}")
    out.append(f"3 MORE over NEW6 {s['MORE'] - s['NEW6']:+.3f}, P(better) {p3:.0%}: {[bool(x) for x in m3]} -> {'met' if all(m3) else 'NOT met'} (MORE over BC {s['MORE'] - s['BC']:+.3f}, P {pm:.0%}; over its own calibration {s['MORE'] - s['MC']:+.3f})")
    print("\n".join(out))
    (C.OUTPUT / "s287.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    {"inputs": inputs, "score": score}[sys.argv[1]]() if len(sys.argv) < 3 or sys.argv[1] == "score" else {"fit": fit, "check": check, "old": old_summers}[sys.argv[1]](int(sys.argv[2]))
