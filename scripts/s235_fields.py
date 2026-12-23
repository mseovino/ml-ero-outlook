"""Sections 235 / 236: REFS P(> FFG) with missing guidance as NaN, and P(24-h rain > 10-yr amount), per run and valid day -> data/processed/s235/fields.npz (land cells, 0-1).
    python -m scripts.s235_fields"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ero import config as C
from scripts.s226_hrrr_last import IX, IY, vd

PR = C.PROCESSED


def one(a):
    s, h = a
    out = {}
    for p in (PR / d / f"refs_{s}{h}.npz" for d in ("refs", "refs_s215", "refs_s221")):
        if not p.exists():
            continue
        with np.load(p, allow_pickle=True) as z:
            K = set(z.files)
            for run, lo in ((("d1", 12), ("o2", 36)) if h == "00" else (("u1", 0), ("m2", 24))):
                v = vd(int(s), int(run[1]) - 1)
                x = [z[k][IY, IX] for n in (3, 6) for t in range(lo, lo + 24 - n + 1, 3) if (k := f"ffri|ppffg|{t}-{t + n}|{n * 1000}|max") in K]
                if len(x) >= 12 and f"F_{run}_{v}" not in out:
                    x = np.stack(x).astype(np.float32)
                    x[x <= -5] = np.nan
                    out[f"F_{run}_{v}"] = np.clip(np.nanmax(x, 0), 0, 100) / 100
                k = f"ffri|tp|{lo}-{lo + 24}|10000|max"
                if k in K and f"R_{run}_{v}" not in out:
                    out[f"R_{run}_{v}"] = np.clip(np.nan_to_num(z[k][IY, IX]), 0, 100).astype(np.float32) / 100
    return out


if __name__ == "__main__":
    J = sorted({(p.stem[5:13], p.stem[13:]) for d in ("refs", "refs_s215", "refs_s221") for p in (PR / d).glob("refs_2026*.npz")})
    O = {}
    with ProcessPoolExecutor(6) as ex:
        for o in ex.map(one, J, chunksize=8):
            O.update(o)
    (PR / "s235").mkdir(exist_ok=True)
    np.savez_compressed(PR / "s235" / "fields.npz", **O)
    print(len(O), "fields;", {f"{a}_{r}": sum(k.startswith(f"{a}_{r}_") for k in O) for a in "FR" for r in ("d1", "o2", "u1", "m2")},
          "days with missing cells:", {r: sum(np.isnan(x).mean() > .02 for k, x in O.items() if k.startswith(f"F_{r}_")) for r in ("d1", "o2", "u1", "m2")})
