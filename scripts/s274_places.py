"""Section 274: a place correction for the Slights and Marginals of our own map (VALIDATION.md 274, plan committed first). Moderates and box counts stay.
    V2A_TAG=2run python -m scripts.s274_places choose <lead> | pick | final <lead> | score"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import json
import sys

import numpy as np

from scripts.s268_ceiling import L, PR, C, IX, IY, csi, day, ground, place, reports, shuffled, sm, warm

D, E = PR / "s274", 1e-6
CUT, PAST = 20240331, 20250630
put = lambda x: (lambda g: (g.__setitem__((IY, IX), x), g)[1])(np.zeros(L.shape))
lgt = lambda p: np.log(np.clip(p, .001, .95) / (1 - np.clip(p, .001, .95)))
wa = lambda V: np.array([warm(int(v)) for v in V])


def onto(s, V, ref, Vr):
    """s mapped by rank, per season, onto the values of ref (our map)."""
    q = np.zeros(s.shape, np.float32)
    for w in (True, False):
        k, a, r = wa(V) == w, np.sort(s[wa(V) == w].ravel()), np.sort(ref[wa(Vr) == w].ravel())
        if k.any():
            c = (np.searchsorted(a, s[k], "left") + np.searchsorted(a, s[k], "right")) / 2 / len(a)
            q[k] = r[np.minimum((c * len(r)).astype(int), len(r) - 1)]
    return q


def sets(d):
    """stand-in, copy and our own map of one lead: {name: (V, probability days x cells)}."""
    c, t, s = np.load(PR / "s273" / f"copy_{d}.npz"), np.load(PR / "s271" / "truth.npz"), np.load(PR / "s271" / f"S_{d}.npz")
    o, V = c["old"], c["v"]
    own = (V[~o], np.nan_to_num(c["fin"][~o]).astype(np.float32))
    k = s["have"] & (t["v"] <= PAST)
    return {"stand": (t["v"][k], onto((s["s1"][k] + s["s2"][k]) / 2, t["v"][k], own[1][:, :], own[0])), "copy": (V[o], c["copy"][o]), "own": own}


def design(V, p, d, arm):
    s = lambda k: np.stack([sm(put(x), k)[L] for x in p]).astype(np.float32)
    n, pl = len(V), place()
    p1 = s(1)
    reg = np.array(json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())["cell_region"], object).reshape(L.shape).astype(str)[L]
    X = [lgt(p), lgt(p1), lgt(s(2.5)), np.broadcast_to(np.unique(reg, return_inverse=True)[1].astype(np.float32), p.shape), np.broadcast_to(pl["urb"], p.shape),
         np.repeat(np.array([int(v) // 100 % 100 for v in V], np.float32)[:, None], p.shape[1], 1)]
    if arm != "N":
        o = shuffled() if arm[0] == "X" else np.arange(p.shape[1])
        X += [np.broadcast_to(pl[m][o], p.shape) for m in ("lat", "lon", "pop", "relief", "q2")]
    if arm.endswith("G"):
        g = ground([int(v) for v in V], d + 1)
        X += [g["n30"], g["n60"]]
    return X, (p > .008) | (p1 > .01)


def learn(train, test, d, arm, c):
    """Model for PP category c or higher from the training sets; its order of the test map's boxes as our map's values."""
    import lightgbm as lgb
    from scripts.s253_ne_moderates import full_truth
    P, A, y = full_truth(), [], []
    for V, p in train:
        X, u = design(V, p, d, arm)
        A.append(np.stack([x[u] for x in X], 1).astype(np.float32))
        y.append((np.stack([P[int(v)][L] for v in V]) >= c)[u])
    m = lgb.train(dict(objective="binary", learning_rate=.08, num_leaves=31, min_data_in_leaf=600, lambda_l2=30, feature_fraction=.7, bagging_fraction=.5, bagging_freq=1, max_bin=63, num_threads=4, verbose=-1, seed=0),
                  lgb.Dataset(np.concatenate(A), np.concatenate(y)), 110)
    V, p = test
    X, u = design(V, p, d, arm)
    s = np.full(p.shape, -20., np.float32)
    s[u] = m.predict(np.stack([x[u] for x in X], 1).astype(np.float32), raw_score=True, num_threads=4)
    s += 1e-5 * lgt(p)
    return onto(s, V, p, V)


def redraw(V, p, qs, qm, w):
    """Our map redrawn: Slight+ boxes by the mix with qs, Marginal+ by the mix with qm; same values, so same counts per season; Moderates fixed."""
    o = p.copy()
    ms, mm = ((1 - w) * lgt(p) + w * lgt(q) + 1e-4 * lgt(p) for q in (qs, qm))
    for s in (True, False):
        k = wa(V) == s
        if not k.any():
            continue
        a, x, y = p[k], ms[k], mm[k]
        f = a < .40 - E
        r, z = np.sort(a[f])[::-1], a.copy()
        n = int((r >= .15 - E).sum())
        i = np.argsort(-x[f], kind="stable")
        t = np.zeros(f.sum(), a.dtype)
        t[i[:n]] = r[:n]
        rest = np.setdiff1d(np.arange(f.sum()), i[:n])
        t[rest[np.argsort(-y[f][rest], kind="stable")]] = r[n:]
        z[f] = t
        o[k] = z
    return o


def choose(d):
    d, S = int(d), sets(int(d))
    V, p = S["copy"]
    k = S["stand"][0] <= CUT
    tr = [(S["stand"][0][k], S["stand"][1][k])]
    np.savez_compressed(D / f"choose_{d}.npz", V=V, p=p, **{a: learn(tr, (V, p), d, a, 2) for a in ("P", "G")})


def pick():
    from scripts.s253_ne_moderates import full_truth
    P, T, res = full_truth(), {}, {}
    for d in (1, 2, 3):
        z = np.load(D / f"choose_{d}.npz")
        T[d] = {k: z[k] for k in z.files}
        T[d]["y"] = np.stack([P[int(v)][L] for v in z["V"]]) >= 2
    f = lambda g: csi(np.concatenate([g(T[d]) for d in T]) >= .15 - E, np.concatenate([T[d]["y"] for d in T]))
    out = [f"copy days, Days 1-3, PP Slight+: copy {f(lambda t: t['p']):.4f}"]
    for a in ("P", "G"):
        for w in (.5, 1.):
            res[a, w] = f(lambda t: redraw(t["V"], t["p"], t[a], t["p"], w))
            out.append(f"arm {a}, weight {w}: {res[a, w]:.4f}")
    a, w = max(res, key=res.get)
    (D / "pick.json").write_text(json.dumps({"arm": a, "w": w}))
    out.append(f"chosen: arm {a}, weight {w}")
    print("\n".join(out))
    (C.OUTPUT / "s274_pick.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


def final(d):
    d, S, a = int(d), sets(int(d)), json.loads((D / "pick.json").read_text())["arm"]
    V, p = S["own"]
    np.savez_compressed(D / f"final_{d}.npz", V=V, p=p, **{f"{n}{c}": learn([S["stand"], S["copy"]], (V, p), d, n, c) for n in (a, "N", "XG" if a == "G" else "X") for c in (1, 2)})


def score():
    from scripts.s200_score import truth
    from scripts.s225_scorecard import REG, card
    from scripts.s253_ne_moderates import full_truth
    P, (_, UR, W), F, c = full_truth(), truth(), reports(), json.loads((D / "pick.json").read_text())
    a, w, out, cards, M, Y = c["arm"], c["w"], [], [], {}, {}
    names = {"B": a, "N": "N", "X": "XG" if a == "G" else "X"}
    for d in (1, 2, 3):
        z = np.load(D / f"final_{d}.npz")
        V, p = z["V"], z["p"]
        k = np.array([int(v) in P and int(v) in W and int(v) in UR for v in V])
        M[d] = {"V": V[k], "A": p[k], **{n: redraw(V, p, z[f"{m}2"], z[f"{m}1"], w)[k] for n, m in names.items()}}
        Y[d] = {"pp": np.stack([P[int(v)][L] for v in V[k]]), "w": np.stack([W[int(v)][L] > 0 for v in V[k]]), "r": np.stack([F[int(v)][L] > 0 if int(v) in F else np.zeros(L.sum(), bool) for v in V[k]])}
    cat = lambda n, ds: np.concatenate([M[d][n] for d in ds])
    tru = lambda n, ds: np.concatenate([Y[d][n] for d in ds])
    res = {}
    lines = (("PP Slight+", "pp", 2, .15), ("PP Marginal+", "pp", 1, .05), ("warnings Slight+", "w", 1, .15), ("flood reports alone Slight+", "r", 1, .15))
    for g, ds in (("Days 1-3", (1, 2, 3)), ("Day 1", (1,)), ("Day 2", (2,)), ("Day 3", (3,))):
        V = np.concatenate([M[d]["V"] for d in ds])
        wk = np.array([day(int(v)).toordinal() // 7 for v in V])
        for sn, k in (("all", V > 0), ("Jun-Sep", wa(V)), ("Oct-May", ~wa(V)), ("2026", V > 20260000)):
            u, i = np.unique(wk[k], return_inverse=True)
            R = np.random.default_rng(0).integers(0, len(u), (4000, len(u)))
            for n, t, lo, th in lines:
                y, H = tru(t, ds)[k] >= lo, {}
                for m in "ABNX":
                    x = cat(m, ds)[k] >= th - E
                    H[m] = np.stack([np.bincount(i, q.sum(1), len(u)) for q in (x & y, x | y)], 1)
                s = {m: h[:, 0].sum() / max(h[:, 1].sum(), 1) for m, h in H.items()}
                q = {m: h[R].sum(1) for m, h in H.items()}
                pb = float(np.mean(q["B"][:, 0] / q["B"][:, 1] > q["A"][:, 0] / q["A"][:, 1]))
                res[g, sn, n] = (s, pb)
                out.append(f"{g} {sn} {n}: ours {s['A']:.4f}, corrected {s['B']:.4f} ({pb:.0%}), no place {s['N']:.4f}, shuffled {s['X']:.4f}")
    warned = [int(((cat(m, (1, 2, 3)) >= .05 - E) & tru("w", (1, 2, 3))).sum()) for m in "AB"]
    V, pp = np.concatenate([M[d]["V"] for d in M]), tru("pp", (1, 2, 3))
    for n, g in REG.items():
        for sn, k in (("Jun-Sep", wa(V)), ("Oct-May", ~wa(V))):
            x, y, t = (cat(m, (1, 2, 3))[k][:, g[L]] >= .15 - E for m in "AB"), 0, pp[k][:, g[L]] >= 2
            x = list(x)
            out.append(f"{n} {sn} Slight+: boxes {x[0].sum()} -> {x[1].sum()}, right {(x[0] & t).sum()} -> {(x[1] & t).sum()}, PP {t.sum()}, score {csi(x[0], t):.3f} -> {csi(x[1], t):.3f}")
    A, B = ({(int(v), d): put(x) for d in M for v, x in zip(M[d]["V"], M[d][m])} for m in "AB")
    v = card("274 Days 1-3", A, B, P, UR, W, cards)
    for sn, f in (("Jun-Sep", lambda q: warm(q[0])), ("Oct-May", lambda q: not warm(q[0])), ("2026", lambda q: q[0] > 20260000)):
        card(f"274 {sn}", {q: x for q, x in A.items() if f(q)}, B, P, UR, W, cards)
    for n in ("Slight+", "Marginal+"):
        s = lambda sn, m, t=f"PP {n}": res["Days 1-3", sn, t][0][m]
        m = [s("all", "B") > s("all", "A") and res["Days 1-3", "all", f"PP {n}"][1] >= .95, all(s(q, "B") >= s(q, "A") for q in ("Jun-Sep", "Oct-May")) and s("2026", "B") > s("2026", "A"),
             warned[1] >= warned[0] if n == "Marginal+" else all(s("all", "B", t) >= s("all", "A", t) - .003 for t in ("warnings Slight+", "flood reports alone Slight+")), s("all", "B") > max(s("all", "N"), s("all", "X")), v == "BETTER"]
        out.append(f"{n}: marks {[bool(x) for x in m]} (scorecard {v}; warned boxes inside a Marginal {warned[0]} -> {warned[1]}) => {'PASS' if all(m) else 'FAIL' if not all(m[:4]) else 'see scorecard'}")
    (C.OUTPUT / "s274.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    (C.OUTPUT / "s274_cards.txt").write_text("\n".join(cards) + "\n", encoding="utf-8")
    print("\n".join(x for x in out if x.startswith(("Days 1-3", "Slight", "Marginal")) or "PP Slight" in x or "boxes" in x))
    print("\n".join(cards))


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
