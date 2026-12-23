"""Section 237: checks of the live REFS step on copies (nothing live is touched).
    V2A_TAG=2run python -m scripts.s237_live_check parity <init> ...      the live download against the data of the tests
    V2A_TAG=2run python -m scripts.s237_live_check fail 1|2|3              every failure path, on copies in a temp directory
    V2A_TAG=2run python -m scripts.s237_live_check storm                   the hookup on the finished maps valid 12-20 on, preliminary truth"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import datetime as dt
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from ero import config as C
from scripts import live_refs as T, refs_last as R

L, PR = R.L, C.PROCESSED
vd = lambda s, d: int(f"{dt.datetime.strptime(s, '%Y%m%d') + dt.timedelta(days=d - 1):%Y%m%d}")


def tested_refs(init, h, run):
    for d in ("refs", "refs_s215", "refs_s221"):
        p = PR / d / f"refs_{init}{h}.npz"
        if p.exists() and (s := R.refs_signal(p, *R.HOURS[run])) is not None:
            return s


def tested_rrfs(init, mid, d):
    from scripts.s200_rrfs_d2 import rain
    from scripts.s226_hrrr_last import ratio
    p, q = PR / ("rrfs_12z" if mid else "rrfs_hourly") / f"rrfs_{init}.npz", PR / "ffg" / f"ffg_{init}.npz"
    if p.exists() and q.exists():
        with np.load(p) as z, np.load(q) as f:
            r = rain(z[f"d{d}_mean"], z[f"d{d}_max"])
            return ratio(r["pk1"], r["pk3"], f["ffg1"], f["ffg3"])


def parity(inits):
    bad = 0
    for s in inits:
        t0, end = dt.datetime.strptime(s, "%Y%m%d"), time.monotonic() + 300
        for run in R.RUNS:
            t = t0 + dt.timedelta(hours=12 if run[0] in "um" else 0)
            J = [] if run == "o3" else [("REFS", tested_refs(s, f"{t:%H}", run), lambda: T.refs(t, *R.HOURS[run], end))]
            J += [] if run == "u1" else [("RRFS", tested_rrfs(s, run[0] == "m", int(run[1])), lambda: T.rrfs(t, T.FIRST[run], s, end))]
            for nm, a, f in J:
                b = f()
                if a is None or b is None:
                    print(s, run, nm, "tested data", a is not None, "| live", b is not None)
                    continue
                g = np.isnan(a[L]) == np.isnan(b[L])
                e = float(np.nanmax(np.abs(a[L] - b[L])))
                bad += (not g.all()) or e > 2e-3
                print(s, run, nm, f"largest difference {e:.5f}, gaps equal {bool(g.all())}, gap share {np.isnan(b[L]).mean():.1%}, max {np.nanmax(b[L]):.2f}")
    print("PARITY", "OK" if not bad else f"FAILED on {bad}")


def fail(part):
    A, res = np.load(PR / "s217" / "finished.npz"), []
    T.START = "20260101"
    s = "20261219"
    sh = {d: A[f"live_{s}_{d}"] for d in (1, 2, 3)}
    sh[4] = sh[3].copy()
    va = {d: vd(s, d) for d in sh}
    same = lambda a, b: all(np.array_equal(a[d], b[d], equal_nan=True) for d in b)
    ok = lambda n, t: res.append(f"{'ok  ' if t else 'FAIL'} {n}")
    real = T.refs, T.rrfs, R.apply
    lab = lambda r: [r.get(str(d), {}).get("source", r.get(str(d), {}).get("reason")) for d in (1, 2, 3)]
    if part == "1":
      with tempfile.TemporaryDirectory() as tmp:
        o = Path(tmp)
        n1, p1, r1 = T.step(s, sh, va, None, o)
        ok(f"normal overnight run {lab(r1)}", all(r1[str(d)]["applied"] for d in (1, 2, 3)))
        ok("Moderates identical, Day 4 untouched, input grids not modified", all(np.array_equal(np.nan_to_num(n1[d])[np.nan_to_num(sh[d]) >= .4], np.nan_to_num(sh[d])[np.nan_to_num(sh[d]) >= .4]) for d in (1, 2, 3)) and n1[4] is sh[4] and same(p1, {d: A[f"live_{s}_{d}"] for d in (1, 2, 3)}))
        T.refs = T.rrfs = lambda *a: 1 / 0
        n2, _, r2 = T.step(s, sh, va, None, o)
        ok("rerun uses the saved signal, same map, no download", same(n2, n1))
        n, _, r = T.step(s, sh, va, None, None)
        ok(f"download crashes -> map unchanged {lab(r)[:1]}", same(n, sh))
    if part == "2":
      T.refs, T.rrfs = (lambda *a: None), real[1]
      n, _, r = T.step(s, sh, va, None, None)
      ok(f"REFS missing -> RRFS {lab(r)}", all("RRFS" in str(x) for x in lab(r)))
      T.refs, T.rrfs = (lambda *a: None), (lambda *a: None)
      n, _, r = T.step(s, sh, va, None, None)
      ok(f"both missing -> map unchanged {lab(r)[:1]}", same(n, sh))
      T.refs, T.rrfs = real[0], real[1]
      n, _, r = T.step(s, sh, va, None, None, budget=-1)
      ok("no time left -> map unchanged", same(n, sh))
      R.apply = lambda *a, **k: np.where(np.nan_to_num(a[1]) >= .40, .30, a[1]).astype(np.float32) + (np.nan_to_num(a[1]) < .4) * .5
      n, _, r = T.step(s, sh, va, None, None)
      ok(f"a result that changes Moderates is refused {lab(r)[:1]}", same(n, sh))
      R.apply = real[2]
      off, T.OFF = T.OFF, C.MODELS / "MANIFEST.json"
      n, _, r = T.step(s, sh, va, None, None)
      ok("off switch", same(n, sh) and r["applied"] is False)
      T.OFF, T.START = off, "20270101"
      n, _, r = T.step(s, sh, va, None, None)
      ok("before the start date", same(n, sh))
    if part == "3":
      T.START, g = "20260101", "20261212"
      q = {d: A[f"live_{g}_{d}"] for d in (1, 2)}
      n, _, r = T.step(g, q, {d: vd(g, d) for d in q}, None, None)
      ok(f"run without guidance {g}: {lab(r)[:2]}", all("filled from RRFS" in str(x) for x in lab(r)[:2]))
      T.rrfs = lambda *a: None
      n, _, r = T.step(g, q, {d: vd(g, d) for d in q}, None, None)
      ok(f"the same with RRFS missing: {lab(r)[:1]}", all("unchanged" in str(x) for x in lab(r)[:2]))
      T.rrfs = real[1]
      u = {1: A[f"16z_{s}_1"]}
      n, _, r = T.step(s, u, {1: vd(s, 1)}, "16z", None)
      ok(f"Day 1 update {lab(r)[:1]}", "12Z REFS" in lab(r)[0])
      T.refs = lambda t, *a: None if t.hour == 12 else real[0](t, *a)
      n, _, r = T.step(s, u, {1: vd(s, 1)}, "16z", None)
      ok(f"Day 1 update before the 12Z REFS is in {lab(r)[:1]}", "00Z REFS" in lab(r)[0])
      T.refs = real[0]
      s = "20261217"
      u = {d: A[f"u20_{s}_{d}"] for d in (2, 3)}
      n, _, r = T.step(s, u, {d: vd(s, d) for d in u}, "u20", None)
      ok(f"Days 2-3 update {lab(r)[1:]}", all("12Z REFS" in x for x in lab(r)[1:]))
    print("\n".join(res))
    print("ALL PASS" if all(x.startswith("ok") for x in res) else "FAILURES")


def storm():
    """The hookup itself (scripts.live_refs.step) on the finished maps of valid 12-20 on: Slight scores, preliminary truth of section 230 (b)."""
    from scripts import s230_new_days as N   # reads the warnings from the NWS feed; its own table is printed above ours
    A, T.START, S = np.load(PR / "s217" / "finished.npz"), "20260101", {}
    for v in N.DAYS:
        for kind, (tag, days) in {None: ("live", (1, 2, 3)), "16z": ("16z", (1,)), "u20": ("u20", (2, 3))}.items():
            for d in days:
                s = f"{dt.datetime.strptime(str(v), '%Y%m%d') - dt.timedelta(days=d - 1):%Y%m%d}"
                if f"{tag}_{s}_{d}" not in A.files:
                    continue
                sh = {d: A[f"{tag}_{s}_{d}"]}
                n, _, r = T.step(s, sh, {d: v}, kind, None)
                q = r[str(d)]
                print(f"valid {v} {tag} Day {d}: {q.get('source') or q.get('reason')}", q.get("cells_before"), "->", q.get("cells_after"))
                for nm, g in (("live", sh[d]), ("REFS", n[d])):
                    b = (np.nan_to_num(g) >= .15) & L
                    S[nm] = S.get(nm, 0) + np.array([[(b & o).sum(), b.sum(), o.sum()] for o in (N.W[v], N.U[v], N.P[v] >= 2)], float)
    for nm, c in S.items():
        x = c[:, 0] / np.maximum(c[:, 1] + c[:, 2] - c[:, 0], 1)
        print(f"{nm}: Slight CSI vs warnings {x[0]:.3f}, UFVS or warned {x[1]:.3f}, preliminary PP {x[2]:.3f}; drawn {c[0, 1]:.0f}, warned inside {c[0, 0]:.0f} of {c[0, 2]:.0f}")


if __name__ == "__main__":
    {"parity": lambda: parity(sys.argv[2:]), "fail": lambda: fail(sys.argv[2]), "storm": storm}[sys.argv[1]]()
