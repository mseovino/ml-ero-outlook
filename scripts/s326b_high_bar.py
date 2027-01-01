"""Section 326b: a High on Days 4-5 in Los Angeles / San Diego, judged by the forecaster's bar (VALIDATION.md 326b, plan committed first). Needs data/processed/s326.npz.
    V2A_TAG=2run python -m scripts.s326b_high_bar     -> output/s326b.txt"""
import os

os.environ.setdefault("V2A_TAG", "2run")
os.environ.setdefault("S251_DIR", "s251d")
import pickle

import numpy as np

from ero import config as C
from scripts import s326_high_d45 as H
from scripts.s326_high_d45 import AR, W, winter

LINES = np.round(np.arange(.60, .901, .01), 2)
lg = lambda p: np.log(np.clip(p, 1e-4, .9999) / (1 - np.clip(p, 1e-4, .9999)))
fourth = lambda P: np.sort(P, 1)[:, -H.BOXES]


def pick(c, good, mod, use):
    """Lowest line with no bad day and at most one false day in four on the days in use; 9 when there is none."""
    for x in LINES:
        h = (c >= x) & use
        if h.any() and not (h & ~mod).any() and (h & ~good).sum() <= h.sum() / 4:
            return x
    return 9.


def main():
    from scripts import s303_score as S3
    from scripts.s253_ne_moderates import full_truth
    from scripts.s268_ceiling import IX, IY
    out = []
    def say(s=""):
        out.append(s); print(s, flush=True)
        (C.OUTPUT / "s326b.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    T, z, b = full_truth(), dict(np.load(C.PROCESSED / "s326.npz")), np.flatnonzero(AR == 1)
    _, v1, P1, _, _ = H.chance((1, 1))
    v = np.array(sorted(set(z["v_4_1"].tolist()) & set(z["v_5_1"].tolist()) & set(v1.tolist())))
    t = np.stack([T[int(x)].ravel()[b] for x in v])
    wz = dict(np.load(C.PROCESSED / "wpc_ero_d15.npz"))
    wp = {int(a) for a, d, c in zip(wz["valid"], wz["day"], wz["cat"]) if d == 1 and (c.ravel()[b] >= 4).any()}
    pp, mod, own = (t >= 4).any(1), (t >= 3).any(1), fourth(P1[np.isin(v1, v)]) >= .80
    wpc = np.isin(v, list(wp))
    good, w, late = pp | wpc | own, winter(v), v >= 20210101
    say(f"{len(v)} days, {len(np.unique(w))} winters. Good days: {good.sum()} (PP High {pp.sum()}, WPC Day 1 High {wpc.sum()}, our Day 1 rule {own.sum()}); our Day 1 rule: {v[own].tolist()}; WPC: {v[wpc].tolist()}")
    P = {d: z[f"P_{d}_1"][np.isin(z[f"v_{d}_1"], v)] for d in (4, 5)}
    rank = {d: z[f"Q_{d}_1"][np.isin(z[f"v_{d}_1"], v)].mean(1) + 1e-3 * z[f"R_{d}_1"][np.isin(z[f"v_{d}_1"], v)].mean(1) for d in (4, 5)}
    c = {("A", 4): fourth(P[4]), ("A", 5): fourth(P[5]), ("C", 4): fourth(1 / (1 + np.exp(-(lg(P[4]) + lg(P[5])) / 2)))}
    hi, lines = {}, {}
    for k, s in c.items():
        L = np.array([pick(s, good, mod, w != x) for x in np.unique(w)])
        hi[k], lines[k] = s >= L[np.searchsorted(np.unique(w), w)], pick(s, good, mod, np.ones(len(v), bool))
        h = hi[k]
        r = np.zeros(len(v), bool)
        r[np.argsort(-rank[k[1]])[:h.sum()]] = True
        for nm, m in (("all winters", np.ones(len(v), bool)), ("since 2021", late)):
            say(f"Arm {k[0]} Day {k[1]}, {nm}: {(h & m).sum()} Highs, {(h & good & m).sum()} good, {(h & ~good & m).sum()} false ({(h & ~mod & m).sum()} bad), PP High {(h & pp & m).sum()} of {(pp & m).sum()}; rain alone {(r & good & m).sum()} good, {(r & ~mod & m).sum()} bad")
        say(f"   lines {L.min():.2f} to {L.max():.2f}, all winters {lines[k]:.2f}: " + " ".join(f"{a}{'H' if x else ''}{'W' if y else ''}{'o' if o else ''}{'' if g else 'false' if q else 'BAD'}({e:.2f})" for a, x, y, o, g, q, e in zip(v[h], pp[h], wpc[h], own[h], good[h], mod[h], s[h])))
        hi["R", k] = r
    for n, a in (("A", (("A", 4), ("A", 5))), ("C + A on Day 5", (("C", 4), ("A", 5)))):
        H2, G2 = np.stack([hi[k] for k in a]), np.stack([hi["R", k] for k in a])
        f, bad, n_h = (H2 & ~good).sum(), (H2 & ~mod).sum(), H2.sum()
        say(f"{n}, Days 4 + 5: {n_h} Highs, {f} false, {bad} bad, PP High days {(H2.any(0) & pp).sum()} of {pp.sum()}, good {(H2 & good).sum()} against rain alone {(G2 & good).sum()}: marks "
            f"1 {'met' if n_h and f <= n_h / 4 and bad <= 1 else 'NOT met'}, 2 {'met' if (H2.any(0) & pp).sum() >= 2 else 'NOT met'}, 3 {'met' if (H2 & good).sum() > (G2 & good).sum() else 'NOT met'}")
    # our own finished maps of the last two winters
    Q = pickle.load(open(S3.D / "base.pkl", "rb"))[0]
    sel = np.array([int(np.flatnonzero(IY * 119 + IX == x)[0]) for x in b])
    for k, s in (("A", 4), 4), (("A", 5), 5), (("C", 4), 4):
        pr = P[s] if k[0] == "A" else 1 / (1 + np.exp(-(lg(P[4]) + lg(P[5])) / 2))
        r = []
        for j, x in enumerate(v):
            if (int(x), s) in Q:
                m = np.nan_to_num(Q[int(x), s][sel]) >= .40 - 1e-6
                n = int((m & (pr[j] >= lines[k])).sum())
                if n:
                    r.append(f"{x}: {n} boxes of {m.sum()} Moderate ({'good' if good[j] else 'false' if mod[j] else 'BAD'}, in PP High {int((m & (pr[j] >= lines[k]) & (t[j] >= 4)).sum())}, PP Moderate or higher {int((m & (pr[j] >= lines[k]) & (t[j] >= 3)).sum())})")
        say(f"Our own maps, arm {k[0]} Day {s}, line {lines[k]:.2f}: " + ("; ".join(r) or "no High"))


if __name__ == "__main__":
    main()
