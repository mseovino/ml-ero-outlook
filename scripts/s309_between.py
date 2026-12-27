"""Section 309d: East cool-season Moderates drawn as often as halfway between WPC and PP (VALIDATION.md 309d, plan committed first).
WPC sets the number only; it is no input.
    V2A_TAG=2run python -m scripts.s309_between          -> output/s309d.txt"""
import os

os.environ.setdefault("V2A_TAG", "2run")
os.environ.setdefault("S251_DIR", "s251d")
import numpy as np
from scipy import ndimage as ndi

from ero import config as C
from scripts import s307_coverage as S
from scripts.s306_storms import L, N8, REG, yr
from scripts.s309_catch import run
from scripts.s309_levels import cut, ix, lgt


def big(g, least=10):
    """Areas of `least` or more boxes, joined where boxes touch or are one apart."""
    if g.sum() < least:
        return []
    lab, n = ndi.label(ndi.binary_dilation(g, N8), N8)
    return [m for h in range(1, n + 1) if (m := (lab == h) & g).sum() >= least]


def main():
    from scripts.s253_ne_moderates import full_truth
    out = []
    def say(s=""):
        out.append(s)
        print(s, flush=True)
        (C.OUTPUT / "s309d.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    P = {t: (g >= 3) & REG for t, g in full_truth().items()}
    z = np.load(S.PR / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): (c >= 3) & REG for v, d, c in zip(z["valid"], z["day"], z["cat"]) if d < 3 and int(v) % 10000 // 100 not in (6, 7, 8, 9)}
    both = sorted(k for k in W if k[0] >= 20211001 and k[0] in P)
    ws = sorted({yr(t) for t, _ in both})
    say(f"days with PP and WPC, East, October-May: {len(both)} maps, {both[0][0]}-{both[-1][0]}, winters {ws}")
    N = {}
    def grade(M, keys):
        """(areas drawn, areas right, boxes, boxes right, PP areas, PP areas caught)"""
        r = np.zeros(6)
        for k in keys:
            m, p = M[k], P[k[0]]
            a, b = big(m), big(p)
            md, pd = (ndi.binary_dilation(np.any(a, 0), N8) if a else np.zeros_like(m)), (ndi.binary_dilation(p, N8) if p.any() else p)   # only drawn areas of 10 or more can catch
            r += [len(a), sum((q & pd).any() for q in a), m.sum(), (m & p).sum(), len(b), sum((q & md).any() for q in b)]
        return r
    def line(n, r, w):
        return f"{n}: {r[0] / w:.1f} areas a winter and day, {r[1] / max(r[0], 1):.0%} right; boxes {r[2] / w:.0f}, {r[3] / max(r[2], 1):.0%} right; PP areas caught {r[5]:.0f} of {r[4]:.0f} ({r[5] / max(r[4], 1):.0%})"
    full = [w for w in ws if sum(yr(t) == w for t, _ in both) > 300]
    keys = [k for k in both if yr(k[0]) in full]
    for d in (0, 1, 2):
        k = [q for q in keys if d in (0, q[1])]
        w = len(full) * (2 if d == 0 else 1)
        a, b = grade(W, k), grade({q: P[q[0]] for q in k}, k)
        N[d] = a[0] / b[0]
        say(f"  {'both days' if d == 0 else f'Day {d}'}, {len(full)} full winters: WPC {a[0] / w:.1f} areas, {a[2] / w:.0f} boxes; PP {b[0] / w:.1f} areas, {b[2] / w:.0f} boxes; WPC / PP {N[d]:.2f}")
    share = (1 + N[0]) / 2
    say(f"target: {share:.0%} of PP's number of areas")
    K, box = [], []
    for d in (1, 2):
        r, b = np.load(S.PR / "s282" / f"table_{d}.npz"), np.load(S.D / f"boxes_{d}.npz")
        A, B, bi, bp = cut(r["v"]), cut(b["v"]), b["i"], b["p"][1].astype(float)
        for t in sorted(set(A) & set(B)):
            h = np.full(L.size, -99.)
            h[bi[slice(*B[t])]] = lgt(bp[slice(*B[t])])
            K.append((t, d)); box.append(h)
    box, at = np.stack(box), {k: j for j, k in enumerate(K)}
    _, B, st = run("rain 1.25 in (307)")
    storm = np.full_like(box, lgt(np.array(.05)))
    for k, q in st.items():
        if k in at:
            for r, x in q:
                storm[at[k], x] = np.maximum(storm[at[k], x], lgt(B[r, 4]))
    se = np.array([yr(t) for t, _ in K])
    old, new = [k for k, s in zip(K, se) if s <= 2019], [k for k, s in zip(K, se) if s > 2019]
    ppn = grade({k: P[k[0]] for k in old}, old)[0]
    best, L0 = {}, {}
    for w in (1, .5, 0):
        x = np.where(box > -90, box + w * storm, -99)
        draw = lambda l, ks: {k: (x[at[k]] >= l).reshape(L.shape) for k in ks}
        lo, hi = np.quantile(x[x > -90], [.80, .9999])
        for _ in range(11):                                  # the line at which the winters to 2019 have the wished number
            l = (lo + hi) / 2
            n = sum(len(big(m)) for m in draw(l, old).values())
            lo, hi = (l, hi) if n > share * ppn else (lo, l)
        L0[w] = l
        a, b = grade(draw(l, old), old), grade(draw(l, new), new)
        best[w] = a[1] / a[0] + a[5] / a[4]
        say(f"\nstorm weight {w}, line {l:.2f}")
        say("    " + line("to 2019   ", a, 2 * len(set(se[se <= 2019]))))
        say("    " + line("since 2021", b, 2 * len(set(se[se > 2019]))))
        ks = [k for k in keys if k in at]
        say("    " + line("the days with WPC", grade(draw(l, ks), ks), 2 * len(full)))
    # looked at afterwards (exploratory): exactly the wished number on the days read, and our own maps
    def exact(x, ks, goal):
        lo, hi = np.quantile(x[x > -90], [.80, .9999])
        for _ in range(11):
            l = (lo + hi) / 2
            n = sum(len(big((x[at[k]] >= l).reshape(L.shape))) for k in ks)
            lo, hi = (l, hi) if n > goal else (lo, l)
        return {k: (x[at[k]] >= l).reshape(L.shape) for k in ks}
    ks = [k for k in keys if k in at]
    pn, wn = grade({k: P[k[0]] for k in ks}, ks)[0], grade(W, ks)[0]
    say(f"\nafterwards: number set on the days with WPC themselves (PP {pn:.0f} areas, WPC {wn:.0f})")
    for w in (1, .5, 0):
        x = np.where(box > -90, box + w * storm, -99)
        for nm, goal in (("as WPC", wn), ("halfway", (pn + wn) / 2), ("as PP", pn)):
            say("    " + line(f"weight {w}, {nm}", grade(exact(x, ks, goal), ks), 2 * len(full)))
    from scripts.s279_east_options import samples
    O = {(v, d): (np.nan_to_num(np.asarray(g, float)) >= .40 - 1e-6) & REG for d in (1, 2) for v, g in samples(d)["ours"] if v <= 20261217 and v in P and (v, d) in at and v % 10000 // 100 not in (6, 7, 8, 9)}
    ko = sorted(O)
    po = grade({k: P[k[0]] for k in ko}, ko)
    say(f"\nafterwards: the days of our own maps ({len(ko)} maps, {ko[0][0]}-{ko[-1][0]}; PP {po[0]:.0f} areas)")
    say("    " + line("our own maps", grade(O, ko), 4))
    for w in (1, .5, 0):
        x = np.where(box > -90, box + w * storm, -99)
        say("    " + line(f"weight {w}, line of the winters to 2019", grade({k: (x[at[k]] >= L0[w]).reshape(L.shape) for k in ko}, ko), 4))
    kw = [k for k in ko if k in W]
    say(f"    of these {len(kw)} maps have WPC: " + line("WPC", grade(W, kw), 4))
    say("    " + line("our own maps on them", grade(O, kw), 4))
    say(f"\nchosen on the winters to 2019: storm weight {max(best, key=best.get)}")
    say("context, " + line("WPC on the same days", grade(W, ks), 2 * len(full)))


if __name__ == "__main__":
    main()
