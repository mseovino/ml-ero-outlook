"""Section 316, scoring (written before any score was seen).    V2A_TAG=2run python -m scripts.s316b_score        -> output/s316.txt
Slight or higher against PP and any flood report, Moderate or higher against PP and serious reports; one national line per category and season, from the other years."""
import numpy as np

from scripts import s316_target as S
from scripts.s268_ceiling import C, IX, IY, L, PR, day, warm
from scripts.score_record import PIECES, REGIONS, pieces

D, LOCK, B = S.D, 20240901, 2000


def cut(s, n):
    """Line that gives n boxes."""
    return np.inf if n < 1 else float(np.partition(s, -n)[-n])


def report_truth(V):
    import pandas as pd
    from ero import grid
    r = pd.read_parquet(PR / "iem_lsr_reports.parquet", columns=["eroday", "lat", "lon", "cause", "sev"])
    r, none = r[r.cause.isin(["flash_rain", "flood_rain"])], np.zeros(L.sum(), bool)
    def f(q):
        by = {int(v): grid.points_within(g.lat.to_numpy(float), g.lon.to_numpy(float))[L] for v, g in q.groupby("eroday")}
        return np.stack([by.get(v, none) for v in V.tolist()])
    return f(r), f(r[r.sev >= 2])


def main():
    t, R = np.load(D / "truth.npz"), np.load(D / "R.npy")
    V, pp, yr = t["v"], t["pp"], S.years()
    any_, ser = report_truth(V)
    w, wk = np.array([warm(int(v)) for v in V]), np.array([day(int(v)).toordinal() // 7 for v in V])
    di, ci, ld = R.T
    have = np.stack([np.bincount(di[ld == d], minlength=len(V)) > 0 for d in S.LEADS])
    pc = pieces()[IY, IX]
    out = []
    say = lambda *a: (print(*a, flush=True), out.append(" ".join(str(x) for x in a)))

    def draw(s, c, cells=None):
        """Maps (lead, day, box) at the line of the other years; cells: a line for these boxes only."""
        m, q = np.zeros((3, len(V), L.sum()), bool), np.ones(L.sum(), bool) if cells is None else cells
        for f in S.YEARS:
            for a in (True, False):
                r = (yr[di] != f) & (w[di] == a) & q[ci]
                n = sum(int((pp[have[d] & (yr != f) & (w == a)][:, q] >= c).sum()) for d in range(3))
                k = (yr[di] == f) & (w[di] == a) & q[ci] & (s >= cut(s[r], n))
                m[ld[k] - 1, di[k], ci[k]] = True
        return m

    ARMS = ("N", "U", "K", "V", "E")
    M = {}
    for a in ARMS:
        M[a, 2] = draw(np.load(D / f"two_{a}_2.npy"), 2)
        M[a, 3] = draw(np.load(D / f"two_{a}_3.npy"), 3) & M[a, 2]
    truth = {"pp2": pp >= 2, "pp3": pp >= 3, "any": any_, "ser": ser}

    def week(m, T, days, cells):
        """Hits and union by week."""
        o = np.zeros((wk.max() - wk.min() + 1, 2))
        for d in range(3):
            q = days & have[d]
            x, y = m[d][q][:, cells], T[q][:, cells]
            o += np.stack([np.bincount(wk[q] - wk.min(), z.sum(1), len(o)) for z in (x & y, x | y)], 1)
        return o
    sc = lambda o: o[..., 0] / np.maximum(o[..., 1], 1)
    alls, wc, cool = np.ones(L.sum(), bool), pc <= 1, ~w
    MARKS = (("West Coast, October-May, PP Slight+", 2, "pp2", cool, wc), ("nation, PP Slight+", 2, "pp2", cool | w, alls), ("nation, June-September, PP Slight+", 2, "pp2", w, alls), ("nation, October-May, PP Slight+", 2, "pp2", cool, alls),
             ("nation, June-September, PP Moderate+", 3, "pp3", w, alls), ("nation, October-May, PP Moderate+", 3, "pp3", cool, alls), ("nation, Slight+ against any flood report", 2, "any", cool | w, alls),
             ("nation, Moderate+ against serious reports", 3, "ser", cool | w, alls), ("West Coast, October-May, PP Moderate+ (no mark)", 3, "pp3", cool, wc))
    rng = np.random.default_rng(0)
    pick, res = {}, {}
    for part, k in (("choosing part, 2021-09..2024-08", V < LOCK), ("FINAL part, 2024-09..2025-12", V >= LOCK)):
        say(f"\n{part}, step 2, Days 1-3: threat score by arm (share of whole-week resamples better than U)")
        say(f"{'':50s}" + "".join(f"{a:>14s}" for a in ARMS))
        for n, c, T, days, cells in MARKS:
            O = {a: week(M[a, c], truth[T], days & k, cells) for a in ARMS}
            u = np.flatnonzero(sum(O.values())[:, 1])
            W = rng.multinomial(len(u), np.ones(len(u)) / len(u), B)
            b = {a: sc(W @ O[a][u]) for a in ARMS}
            res[part[:5], n] = {a: (sc(O[a].sum(0)), (b[a] > b["U"]).mean()) for a in ARMS}
            say(f"{n:50s}" + "".join(f"{x:8.3f} " + ("     " if a == "U" else f"({p:3.0%})".rjust(5)) for a, (x, p) in res[part[:5], n].items()))
        if part[0] == "c":
            pick = {a: np.mean([res["choos", MARKS[i][0]][a][0] for i in (0, 1)]) for a in "KVE"}
            best = max(pick, key=pick.get)
            say("chosen:", best, {a: round(float(x), 4) for a, x in pick.items()})
    F = {n: res["FINAL", n] for n, *_ in MARKS}
    ok1 = F[MARKS[0][0]][best][1] >= .9
    ok2 = all(F[MARKS[i][0]][best][0] >= F[MARKS[i][0]]["U"][0] - .003 for i in (2, 3, 4, 5))
    ok3 = all(F[MARKS[i][0]][best][0] >= F[MARKS[i][0]]["U"][0] - .003 for i in (6, 7))
    say(f"\nmarks of {best} on the final part: (1) West Coast better in 90% {bool(ok1)}, (2) nation not lower {bool(ok2)}, (3) reports not lower {bool(ok3)} -> {'PASS' if ok1 and ok2 and ok3 else 'FAIL'}")

    say("\nStep 1 alone, October-May, all years: Slight boxes drawn at one national line / PP Slight boxes, then threat score against PP Slight+")
    names = PIECES
    say(f"{'':24s}" + "".join(f"{a:>16s}" for a in "UKVE"))
    P1 = {a: draw(np.load(D / f"one_{a}.npy"), 2) for a in "UKVE"}
    for i, n in enumerate(names):
        c = pc == i
        r = []
        for a in "UKVE":
            o = week(P1[a], truth["pp2"], cool, c)
            f, p = sum(P1[a][d][cool & have[d]][:, c].sum() for d in range(3)), sum(truth["pp2"][cool & have[d]][:, c].sum() for d in range(3))
            r.append(f"{f / max(p, 1):7.2f}x  {sc(o.sum(0)):.3f}")
        say(f"{n:24s}" + "".join(f"{x:>16s}" for x in r))
    say("\nStep 1 alone, West Coast at its own line (placement only), October-May, threat score against PP Slight+, all years:")
    say("   " + ", ".join(f"{a} {sc(week(draw(np.load(D / f'one_{a}.npy'), 2, wc), truth['pp2'], cool, wc).sum(0)):.3f}" for a in "UKVE"))
    (C.OUTPUT / "s316.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
