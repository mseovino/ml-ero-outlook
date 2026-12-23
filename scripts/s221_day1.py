"""Section 221: 12Z REFS in the 16Z Day 1 update (VALIDATION.md 221, pre-registered).
    V2A_TAG=2run python -m scripts.s221_day1 cloud | build | score"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import datetime as dt
import sys

import numpy as np

from ero import config as C
from scripts import s212_seats as S
from scripts.s201_score import base
from scripts.s215_prob import COOL, adjust, slight_p

IY, IX, L = S.IY, S.IX, S.L
D = C.PROCESSED / "s221"
D.mkdir(exist_ok=True)


def cloud():
    """Archived live 16Z updates and their overnight runs, from the status-diag branch."""
    import base64
    import subprocess
    t = subprocess.run(["git", "show", "origin/status-diag:diag.txt"], capture_output=True, text=True, encoding="utf-8").stdout
    (D / "cloud.npz").write_bytes(base64.b64decode(t.split("NPZ_BEGIN\n")[1].split("\nNPZ_END")[0]))
    z = np.load(D / "cloud.npz")
    u, o = (sorted(k[2:] for k in z.files if k.startswith(n)) for n in ("U_", "O_"))
    print(len(u), "updates", u[0], u[-1], "| overnight runs", len(o))
    print("\n".join(x for x in t.split("NPZ_BEGIN")[0].splitlines() if x.startswith("2026") and ("None" not in x[-6:] or "'06': 0, '12': 0" not in x))[:3000])


def odds(s, h):
    for q in ("refs", "refs_s221" if h == 12 else "refs_s215"):
        f = C.PROCESSED / q / f"refs_{s}{h:02d}.npz"
        if f.exists():
            break
    else:
        return None
    a = 0 if h == 12 else 12
    with np.load(f, allow_pickle=True) as z:
        K = set(z.files)
        x = [z[k] for n in (3, 6) for t in range(a, a + 24 - n + 1, 3) if (k := f"ffri|ppffg|{t}-{t + n}|{n * 1000}|max") in K]
    return (np.clip(np.nan_to_num(np.nanmax(np.stack(x), 0)), 0, 100) / 100)[IY, IX].astype(np.float32) if len(x) >= 12 else None


def build():
    import lightgbm as lgb
    from ero import features3
    bst = lgb.Booster(model_file=str(C.MODELS / "v2a_hrrr_lgbm_2run.txt"))
    B, AN, cl = base(1), S.antecedent(), np.load(D / "cloud.npz")
    out, why, chk = {}, {}, []
    for s in S.DAYS:
        v = S.vday(s, 1)
        if v not in B:
            why[s] = "no overnight first guess"
            continue
        p = np.zeros(L.shape, np.float32)
        p[IY, IX] = B[v]
        live = f"U_{s}" in cl.files
        f = C.PROCESSED / "hrrr_u16" / f"hrrr_d1_{s}.npz"
        g = None
        if f.exists():
            with np.load(f) as z:
                new = {h: tuple(np.nan_to_num(z[f"{s}{h}_{k}"].astype(np.float32)) for k in ("mean", "max")) for h in ("06", "12") if f"{s}{h}_mean" in z.files and not np.isnan(z[f"{s}{h}_mean"]).all((1, 2)).any()}
            hr, fp, qp = S.runs_hrrr(s), C.PROCESSED / "ffg" / f"ffg_{s}.npz", C.PROCESSED / "ffg_q05" / f"ffg_{s}.npz"
            if len(new) == 2 and {"18", "00"} <= set(hr) and fp.exists() and qp.exists():
                fg, q = dict(np.load(fp)), dict(np.load(qp))
                if v in AN:
                    an = AN[v]
                else:
                    a = features3.antecedent_stage4(dt.datetime.strptime(s, "%Y%m%d").date())
                    an = {k: a[k][IY, IX].astype(np.float32) for k in ("st4_q24_mean", "st4_q72_mean", "st4_q72_mean_max5")}
                c = [S.hr_cols(F, S.stage_a(bst, F, s, an), fg, q) for F in (S.pair_feats(hr["18"], hr["00"]), S.pair_feats(new["06"], new["12"]))]
                g = S.shift(1, p, *c)[0]
        if live:
            if g is not None:
                chk.append((s, float(np.abs(g - cl[f"U_{s}"])[L].max()), float(np.corrcoef(g[L], cl[f"U_{s}"][L])[0, 1])))
            g = cl[f"U_{s}"]
            if f"O_{s}" in cl.files:
                chk.append((s + " overnight, archive vs table", float(np.abs(cl[f"O_{s}"][IY, IX] - B[v]).max()), 1.))
        a, b = odds(s, 12), odds(s, 0)
        if g is None or a is None or b is None:
            why[s] = "no " + " / ".join(n for n, x in (("update", g), ("12Z REFS", a), ("00Z REFS", b)) if x is None)
            continue
        out.update({f"U_{v}": np.nan_to_num(g[IY, IX]).astype(np.float32), f"O_{v}": B[v].astype(np.float32), f"F12_{v}": a, f"F00_{v}": b})
    np.savez_compressed(D / "fields.npz", **out)
    print(len(out) // 4, "days; left out", why)
    w = sorted(chk, key=lambda x: -x[1])
    print("checks (largest difference, correlation):", w[:4], "| overnight table matches archive on", sum(x[1] < 1e-3 for x in chk if "table" in x[0]), "of", sum("table" in x[0] for x in chk))


def score():
    from scripts.s200_score import boot, truth
    from scripts.s201_score import equal_area, sk
    z, (_, UR, W), out = np.load(D / "fields.npz"), truth(), []
    A = sorted(int(k[2:]) for k in z.files if k.startswith("U_"))
    P = S.pp(A)
    V = [v for v in A if v in P and v in UR and v in W and v <= 20261219]
    U, O, F12, F00 = (np.stack([z[f"{n}_{v}"] for v in V]).astype(float) for n in ("U", "O", "F12", "F00"))
    y, w, cat = (np.stack([q[v][IY, IX] for v in V]).astype(float) for q in (UR, W, P))
    cat, cool, srt = cat.astype(int), np.array(V) >= COOL, np.sort(U.ravel())
    adj = lambda p, F: adjust(S.lgt(p), F[..., None], y, V, False, [2.3])[0] + 1e-6 * p
    R = {"O overnight": S.lgt(O), "O + 00Z REFS": adj(O, F00), "E1 update + 12Z": adj(U, F12), "E2 update + 12Z/00Z": adj(U, (F12 + F00) / 2), "E3 overnight + 12Z": adj(O, F12)}
    for n, e in R.items():
        q = np.empty_like(srt)
        q[np.argsort(e.ravel(), kind="stable")] = srt
        q = q.reshape(U.shape)
        c, pb = equal_area(U, e, cat, V, 7)
        T = [(equal_area(U[k], e[k], cat[k], [v for v, t in zip(V, k) if t], 7)[0], slight_p(U[k], e[k], cat[k], [v for v, t in zip(V, k) if t])) for k in (~cool, cool)]
        pw, pu = (boot(np.stack([((a - t) ** 2).sum(1) for a in (U, q)], 1), V, blk=7) for t in (w, y))
        r = {"a": c[1, :2].mean() > c[0, :2].mean() and pb >= .967, "b": c[1, 1] >= c[0, 1], "c": all(x[1, 1] >= x[0, 1] - .003 for x, _ in T), "d": pw < .5}
        out += [f"{n} vs live 16Z update: {len(V)} days ({(~cool).sum()} warm, {cool.sum()} cool): MRGL+ {c[0, 0]:.3f} -> {c[1, 0]:.3f}, SLGT+ {c[0, 1]:.3f} -> {c[1, 1]:.3f}, .40 {c[0, 2]:.3f} -> {c[1, 2]:.3f}; P(better) {pb:.1%}",
                "      " + "; ".join(f"{h} MRGL+ {x[0, 0]:.3f} -> {x[1, 0]:.3f}, SLGT+ {x[0, 1]:.3f} -> {x[1, 1]:.3f} (P(better) {s:.0%}), .40 {x[0, 2]:.3f} -> {x[1, 2]:.3f}" for h, (x, s) in zip(("warm", "cool"), T)),
                f"      skill vs warnings {sk(U, w):.4f} -> {sk(q, w):.4f}, P(worse) {pw:.0%}; vs UFVS with reports {sk(U, y):.4f} -> {sk(q, y):.4f}, P(worse) {pu:.0%}" + (f"; rules { {k: bool(x) for k, x in r.items()} } -> {'PASS' if all(r.values()) else 'FAIL'}" if n[0] == "E" else " (reference)")]
    for h, k in (("warm", ~cool), ("cool", cool)):
        m = (w[k] > 0) & (U[k] < .15)
        n = w[k] == 0
        out.append(f"{h}: warned cells outside the update's Slight {m.sum()}: REFS odds 10%+ in {(F00[k][m] >= .1).mean():.0%} (00Z) / {(F12[k][m] >= .1).mean():.0%} (12Z); no-warning cells {(F00[k][n] >= .1).mean():.1%} / {(F12[k][n] >= .1).mean():.1%}")
    print("\n".join(out))
    (C.OUTPUT / "s221.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    globals()[sys.argv[1]]()
