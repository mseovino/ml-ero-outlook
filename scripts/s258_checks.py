"""Section 258, checks after the result (decide nothing): the inputs line up with the truth, a fit made only for ranking inside an area, and REFS against our own values on the same maps.
    S251_DIR=s251d V2A_TAG=2run python -m scripts.s258_checks   -> output/s258b.txt"""
import numpy as np

from ero import config as C, grid
from scripts import s258_stretch as S

out = []


def say(s=""):
    print(s, flush=True)
    out.append(s)


def main():
    from scripts.s253_ne_moderates import full_truth
    T, P, L = dict(np.load(S.D / "boxes.npz")), full_truth(), grid.land_mask()
    keys = sorted({(int(v), int(d)) for v, d in zip(T["v"], T["d"])})
    auc = {}
    for v, d in keys[::4]:
        y = (P[v] >= 2)[L]
        for k, x in S.ratios(v, d).items():
            x = np.nan_to_num(x)
            for lab, z in ((k, x), (k + " upside down", x[::-1])):
                r = S.rankdata(z[L])
                n = y.sum()
                if n:
                    auc.setdefault(lab, []).append((r[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n)))
    say("Check 1. Rain over guidance against PP Slight or higher, all land: " + ", ".join(f"{k} {np.mean(x):.2f}" for k, x in sorted(auc.items())))
    mixed = {}
    for a in np.unique(T["area"]):
        k = np.flatnonzero(T["area"] == a)
        n = T["right"][k].sum()
        if n >= 3 and len(k) - n >= 3:
            mixed[int(a)] = k
    boot = lambda g: (np.asarray(g)[np.random.default_rng(0).integers(0, len(g), (10000, len(g)))]).mean(1)
    Z = dict(T)
    for c in S.BASE + S.POS + S.AGR:                   # each signal minus its mean in the area, right minus the area's share: only the ranking inside is fitted
        Z[c] = T[c].copy()
        for a in np.unique(T["area"]):
            k = T["area"] == a
            Z[c][k] -= T[c][k].mean()
    q = np.isin(T["area"], list(mixed))
    Z = {k: x[q] for k, x in Z.items()}
    mz = {a: np.flatnonzero(Z["area"] == a) for a in mixed}
    R = {n: S.storms(S.within(S.oof(Z, c), Z, mz), Z, mz) for n, c in (("base", S.BASE), *S.ARMS.items())}
    ks = sorted(R["base"])
    b = np.array([R["base"][s] for s in ks])
    say(f"Check 2. Fitted on mixed areas only, signals relative to the area mean ({len(ks)} storms): baseline {b.mean():.3f}")
    for n in S.ARMS:
        g = np.array([R[n][s] for s in ks]) - b
        B = boot(g)
        say(f"  {n:2s} {b.mean() + g.mean():.3f}, gain {g.mean():+.3f} ({np.quantile(B, .025):+.3f} to {np.quantile(B, .975):+.3f}, P(higher) {(B > 0).mean():.0%}); better / worse {(g > 1e-9).sum()} / {(g < -1e-9).sum()}")
    sub = {a: k for a, k in mixed.items() if np.isfinite(T["refs"][k]).all()}
    say(f"Check 3. REFS odds of rain above guidance (00Z run, Days 1-2) on the {len(sub)} mixed areas that have them")
    V = {n: S.storms(S.within(T[n], T, sub), T, sub) for n in ("refs", "raw", "fin", "r_aifs", "r_gefs", "r_hrrr")}
    ks = sorted(V["refs"])
    for n in V:
        w = [s for s in ks if s in V[n]]
        g = np.array([V["refs"][s] - V[n][s] for s in w])
        B = boot(g)
        say(f"  {n:6s} {np.mean([V[n][s] for s in w]):.2f} ({len(w)} storms)" + ("" if n == "refs" else f"; REFS minus this {g.mean():+.2f} ({np.quantile(B, .025):+.2f} to {np.quantile(B, .975):+.2f}), higher in {(g > 0).sum()} of {len(g)}"))
    for s in ks:
        k = T["storm"] == s
        say(f"    storm from {int(T['v'][k].min())}: areas {sum(int(T['storm'][x[0]]) == s for x in sub.values())}, REFS {V['refs'][s]:.2f}, raw {V['raw'][s]:.2f}, finished {V['fin'][s]:.2f}")
    m = np.array([S.cool(int(v)) for v in T["v"]])
    a1 = {a: (T["right"][T["area"] == a].mean(), bool(m[T["area"] == a][0]), int(T["storm"][T["area"] == a][0]), int(T["v"][T["area"] == a][0])) for a in np.unique(T["area"])}
    for lab, c in (("June-September", False), ("October-May", True)):
        x = [r for r in a1.values() if r[1] == c]
        say(f"{lab}: {len(x)} areas in {len({r[2] for r in x})} storms, none right {sum(r[0] == 0 for r in x)}, storms with no right box at all {len({r[2] for r in x}) - len({r[2] for r in x if r[0] > 0})}")
    (C.OUTPUT / "s258b.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
