"""Section 266: cool-season Slights without the AIGEFS, Moderates with it (VALIDATION.md 266, pre-registered).
    V2A_TAG=2run python -m scripts.s266_cool_slights replay INIT [INIT ..]   one 00Z run through the live code with the AIGEFS (A) and with it blank (M)
    V2A_TAG=2run python -m scripts.s266_cool_slights collect                 laptop and cloud replays -> data/processed/s266/fall.npz
    S251_DIR=s251d V2A_TAG=2run python -m scripts.s266_cool_slights score    the rule, output/s266.txt"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import base64
import contextlib
import datetime as dt
import io
import json
import subprocess
import sys

import numpy as np

from ero import config as C, grid

D, L, E6 = C.PROCESSED / "s266", grid.land_mask(), 1e-6
_load = np.load


class _View(dict):
    """An npz file held in memory (keys, .files, with-block)."""
    files = property(lambda self: list(self))

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass


@contextlib.contextmanager
def blank():
    """Every AIGEFS input missing, as on a night without it; nothing on disk is touched."""
    from ero import stack
    old, swap = stack.ai_path, {"v20_inputs_live_2run", "d45_inputs"}

    def load(p, *a, **k):
        z = _load(p, *a, **k)
        if getattr(p, "parent", None) is None or p.parent.name not in swap:
            return z
        with z:
            return _View({n: np.full_like(z[n], np.nan) if "ag_pk6" in n or "ag_peak6" in n else z[n] for n in z.files})
    stack.ai_path = lambda n, init: C.PROCESSED / "no_such_file.npz" if n == "aigefs" else old(n, init)
    np.load = load
    try:
        yield
    finally:
        stack.ai_path, np.load = old, _load


def replay(inits):
    from ero import plot, stack
    from scripts import hfa, live_impact_overlay as LI, live_modelb as MB
    from scripts.build_dryness import OUT, Dryness
    from scripts.live_v12 import addon_A, eps_block
    from scripts.predict_base_2026 import PLAN, _init_worker, one as base_rows
    from scripts.s117_replay import stack_inputs
    plot.ero_map = MB.sev_map = lambda *a, **k: None
    rd = lambda p: json.loads(p.read_text(encoding="utf-8"))
    m, e2, dry = rd(hfa.MODEL_U), rd(C.MODELS / "stack_e2.json"), None
    _init_worker(PLAN[m["base"]])
    for s in inits:
        init = dt.datetime.strptime(s, "%Y%m%d")
        if (OUT / f"{s}.npz").exists():
            d30 = _load(OUT / f"{s}.npz")["d30"]
        else:                                               # read only; dryness_for would rewrite the shared daily file
            dry = dry or Dryness()
            d30 = dry.grids(init)["d30"]
        ag, note = stack.ai_path("aigefs", init).exists(), []
        for arm in ("A", "M"):
            out = D / "replay" / arm / s
            out.mkdir(parents=True, exist_ok=True)
            with blank() if arm == "M" else contextlib.nullcontext():
                rows = base_rows(init)
                for d, (X, Hu, _) in stack_inputs(init).items():
                    p = np.where(L, stack.predict(m, d, np.hstack([X, Hu])).reshape(L.shape), 0).astype(np.float32)
                    np.savez_compressed(out / f"day{d}_v20.npz", prob=p, stack=np.array(hfa.MODEL_U.name))
                for d in (4, 5):
                    eb, r = eps_block(init, d), rows[rows.day == d]
                    if eb is None or r.empty:
                        continue
                    b = np.zeros(L.shape, np.float32)
                    b[r.iy.values, r.ix.values] = r.prob.values
                    f = stack.v12_fields(init, d)
                    X = np.hstack([stack.v12_design(plot.smooth_prob(b).ravel(), {k: v.ravel() for k, v in f.items()}), addon_A(init, d).reshape(-1, 3), eb])
                    np.savez_compressed(out / f"day{d}_v12e.npz", prob=np.where(L, stack.predict(e2, d, X).reshape(L.shape), 0).astype(np.float32))
                with np.load(C.PROCESSED / "v20_inputs_live_2run" / f"{s}.npz") as z:
                    aifs = {d: z[f"{d}_aifs_tot"] / 25.4 for d in (1, 2, 3) if f"{d}_aifs_tot" in z.files}
                MB.run(init, out, v12_dir=out, base="v20", v20_dir=out)
                LI.write(s, out, d30, aifs, "replay")
        for d in range(1, 6):
            a, b = (D / "replay" / x / s / f"day{d}_impactov.npz" for x in "AM")
            if a.exists() and b.exists():
                a, b = (np.nan_to_num(_load(x)["prob"]) for x in (a, b))
                note.append(f"D{d} S {(a >= .15).sum()} -> {(b >= .15).sum()}")
        print(f"DONE {s}: AIGEFS there {ag}; " + ", ".join(note), flush=True)


def pack(inits):
    """The finished maps of some runs as one text block (cloud runner)."""
    o = {}
    for s in inits:
        for arm in "AM":
            for p in sorted((D / "replay" / arm / s).glob("day[1-5]_impactov.npz")):
                o[f"{arm}_{s}_{p.name[3]}"] = np.nan_to_num(_load(p)["prob"]).astype(np.float32)
    b = io.BytesIO()
    np.savez_compressed(b, **o)
    print("NPZ_BEGIN\n" + base64.b64encode(b.getvalue()).decode() + "\nNPZ_END")


def collect():
    o, ref = {}, _load(C.PROCESSED / "s205" / "fall.npz")
    for g in range(13):
        t = subprocess.run(["git", "show", f"origin/status-diag-n{g:02d}:diag.txt"], capture_output=True, text=True, encoding="utf-8").stdout
        print("\n".join(x[:160] for x in t.splitlines() if x.startswith(("DONE", "Traceback")) or "Error" in x[:80]))
        if "NPZ_BEGIN" in t:
            with np.load(io.BytesIO(base64.b64decode(t.split("NPZ_BEGIN\n")[1].split("\nNPZ_END")[0]))) as z:
                o.update({k: z[k] for k in z.files})
    for p in sorted((D / "replay").glob("[AM]/2026*/day[1-5]_impactov.npz")):
        o[f"{p.parent.parent.name}_{p.parent.name}_{p.name[3]}"] = np.nan_to_num(_load(p)["prob"]).astype(np.float32)
    np.savez_compressed(D / "fall.npz", **o)
    e = {k[2:]: float(np.abs(o[k] - ref["LIVE_impactov_" + k[2:]]).max()) for k in o if k[0] == "A" and "LIVE_impactov_" + k[2:] in ref.files}
    print(f"{sum(k[0] == 'A' for k in o)} maps with, {sum(k[0] == 'M' for k in o)} without; A against the 12/23 replay: {len(e)} maps, {sum(x > .02 for x in e.values())} differ by more than .02, largest {max(e.values(), default=0):.3f}")


def combine(a, m):
    """X: the Slights of M, everything else from A."""
    x = np.where((m >= .15 - E6) & (a < .15 - E6), np.clip(m, .15, .39), a)
    return np.where((a >= .15 - E6) & (a < .40 - E6) & (m < .15 - E6), .149, x)


def score():
    from scripts import refs_last as R
    from scripts.s200_score import truth
    from scripts.s225_scorecard import REG
    from scripts.s253_ne_moderates import full_truth
    P, (_, UR, W), z, out, M = full_truth(), truth(), _load(D / "fall.npz"), [], {}
    ow = np.isin(_load(C.PROCESSED / "s251d" / "area.npy"), (6, 7))
    vd = lambda s, d: int(f"{dt.datetime.strptime(s, '%Y%m%d') + dt.timedelta(days=d - 1):%Y%m%d}")
    ok = lambda v: v != 20261015 and v < 20261218 and v in P and v in UR and v in W
    for k in z.files:
        a, s, d = k.split("_")
        if a == "A" and "M" + k[1:] in z.files and ok(vd(s, int(d))):
            A, B = z[k].astype(float), z["M" + k[1:]].astype(float)
            M[vd(s, int(d)), int(d)] = [A, combine(A, B), B]
    n0 = len(M)
    for d, run in ((1, "d1"), (2, "o2"), (3, "o3")):                       # the live REFS / RRFS step, tables without the scored month
        q = _load(R.PART / f"part_{run}.npz")
        V, sig = [int(v) for v in q["V"]], q["R" if d == 3 else "F"].astype(float)
        mo = np.array([v // 100 for v in V])
        for m in sorted({v // 100 for v, e in M if e == d}):
            t = mo != m
            T = {f"{run}_{n}": x for n, x in R.tables(q["P"][t].astype(float), q["F"][t].astype(float), [v for v, u in zip(V, t) if u], q["R"][t].astype(float)).items()}
            for v in [v for v, e in M if e == d and v // 100 == m and v in V]:
                g = np.zeros(L.shape)
                g[L] = sig[V.index(v)]
                M[v, d] = [np.nan_to_num(R.apply(run, x, g, v, source="rrfs" if d == 3 else "refs", model=T)).astype(float) for x in M[v, d]]
    out.append(f"{n0} maps, valid {min(M)[0]} to {max(M)[0]}")
    csi = lambda q: q[..., 0] / np.maximum(q[..., 1] + q[..., 2] - q[..., 0], 1)
    tri = lambda a, b: np.array([(a & b).sum(), a.sum(), b.sum()], float)
    for grp, K in (("Days 1-3", (1, 2, 3)), ("Days 4-5", (4, 5))):
        ks = sorted(k for k in M if k[1] in K)
        land = L & ~ow if grp == "Days 1-3" else L
        Q, B = np.zeros((len(ks), 3, 4, 3)), np.zeros((len(ks), 3))         # arms A, X, M; PP Slight+, PP Marginal+, warnings, PP Moderate+
        for i, (v, d) in enumerate(ks):
            for j, x in enumerate(M[v, d]):
                s = land & (x >= .15 - E6)
                Q[i, j] = tri(s, land & (P[v] >= 2)), tri(land & (x >= .05 - E6), land & (P[v] >= 1)), tri(s, land & (W[v] > 0)), tri(land & (x >= .40 - E6), land & (P[v] >= 3))
                B[i, j] = ((x - (UR[v] > 0))[land] ** 2).sum()
        t, b = csi(Q.sum(0)), B.sum(0)
        wk = np.unique([dt.datetime.strptime(str(v), "%Y%m%d").toordinal() // 7 for v, _ in ks], return_inverse=True)[1]
        c = np.stack([Q[wk == w].sum(0) for w in range(wk.max() + 1)])
        Y = csi(c[np.random.default_rng(0).integers(0, len(c), (2000, len(c)))].sum(1))
        out.append(f"\n{grp}: {len(ks)} maps, {len(c)} weeks")
        for j, n in enumerate(("A with AIGEFS", "X Slights without", "M none")):
            q = Q[:, j].sum(0)
            out.append(f"  {n:18s} PP Slight+ {t[j, 0]:.4f} ({q[0, 1]:.0f} boxes, {q[0, 0]:.0f} right, PP {q[0, 2]:.0f}) | Marginal+ {t[j, 1]:.4f} | warnings Slight+ {t[j, 2]:.4f} | Moderate+ {t[j, 3]:.4f} ({q[3, 1]:.0f}, {q[3, 0]:.0f} right) | Brier {b[j] / b[0] - 1:+.2%}")
        dif = Y[:, 1, 0] - Y[:, 0, 0]
        out.append(f"  X minus A, PP Slight+: {t[1, 0] - t[0, 0]:+.4f}, higher in {(dif > 0).mean():.0%} of resamples (90% range {np.quantile(dif, .05):+.4f} to {np.quantile(dif, .95):+.4f})")
        ev = {}
        for v, d in ks:
            for side, w in (("W", land & (grid.LON2D < -105)), ("E", land & (grid.LON2D >= -105))):
                g = [w & (x >= .15 - E6) for x in M[v, d][:2]]
                r = [2 * (y & (P[v] >= 2)).sum() - y.sum() for y in g]
                e = ev.setdefault((v, side), [0, 0])
                e[0] += int(r[1] - r[0])
                e[1] += int((g[0] != g[1]).sum())
        ch = {k: e[0] for k, e in ev.items() if e[1]}
        up, dn = sum(x > 0 for x in ch.values()), sum(x < 0 for x in ch.values())
        by = {d: csi(Q[[k[1] == d for k in ks]].sum(0))[:, 0] for d in K}
        mk = [bool(t[1, 0] - t[0, 0] >= .005 and (dif > 0).mean() >= .8), bool(up >= 1.5 * dn and up > 0),
              bool(t[1, 2] >= t[0, 2] - .003 and b[1] <= 1.001 * b[0]), bool(t[1, 1] >= t[0, 1] - .002 and all(y[1] >= y[0] - .005 for y in by.values()))]
        out.append(f"  storm-days with a changed Slight area: {len(ch)}, better {up}, worse {dn}; worst {sorted((x, *k) for k, x in ch.items())[:4]}, best {sorted((x, *k) for k, x in ch.items())[-4:]}")
        out.append("  by lead day, A / X / M: " + "; ".join(f"Day {d} " + " / ".join(f"{x:.3f}" for x in y) for d, y in by.items()))
        for n, r in REG.items():
            q = [[tri(land & r & (x >= .15 - E6), land & r & (P[v] >= 2)) for x in M[v, d][:2]] for v, d in ks]
            q = np.sum(q, 0)
            out.append(f"  {n:6s} Slight+ boxes {q[0, 1]:.0f} -> {q[1, 1]:.0f} (PP {q[0, 2]:.0f}), right {q[0, 0]:.0f} -> {q[1, 0]:.0f}, threat score {csi(q)[0]:.3f} -> {csi(q)[1]:.3f}")
        out.append(f"  marks {mk} => {'PASS' if all(mk) else 'FAIL'}")
    (C.OUTPUT / "s266.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    {"replay": lambda: replay(sys.argv[2:]), "pack": lambda: pack(sys.argv[2:]), "collect": collect, "score": score}[sys.argv[1]]()
