"""Read the score box (BSS, MRGL/SLGT/MDT/HIGH FC) printed on WPC ERO-verification images by template matching.

Templates come from images whose values were read by eye (KNOWN below); `validate` re-reads those and reports
mismatches. `read_all` writes data/processed/site_scores.csv for every downloaded image.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from ero import config as C

SITE = C.RAW / "site_scores"
FIELDS = ["BSS", "MRGL", "SLGT", "MDT", "HIGH"]
G = (14, 20)  # glyph template size (w, h)


def _box(img):
    a = np.asarray(img.convert("L"), dtype=np.float32) / 255
    h, w = a.shape
    x0, y0, x1, y1 = int(w * 0.865), int(h * 0.765), w - 2, int(h * 0.935)
    ink = a[y0:y1, x0:x1] < 0.5
    ink[:, ink.mean(0) > 0.4] = False  # map frame / box border lines
    ink[ink.mean(1) > 0.6, :] = False
    return ink


def _runs(mask1d, min_gap=0):
    """Contiguous runs of True, merging runs separated by at most `min_gap` False pixels."""
    idx = np.nonzero(mask1d)[0]
    if not len(idx):
        return []
    out, s, p = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - p > min_gap + 1:
            out.append((s, p + 1))
            s = i
        p = i
    out.append((s, p + 1))
    return out


def _lines(ink):
    rows = _runs(ink.sum(1) >= 2, min_gap=1)
    return [r for r in rows if 10 <= r[1] - r[0] <= 40][:5]


def _glyphs(line):
    """Columns of ink split into glyphs; returns list of (x0, x1, bitmap cropped to its own rows)."""
    out = []
    for x0, x1 in _runs(line.any(0), min_gap=0):
        g = line[:, x0:x1]
        if g.sum() <= 3:  # specks (dotted grid lines)
            continue
        r = _runs(g.any(1), min_gap=0)
        out.append((x0, x1, g, (r[0][0], r[-1][1]) if r else (0, 0)))
    return out


def _value_glyphs(line):
    gl = _glyphs(line)
    H = line.shape[0]
    eq = None
    for i, (x0, x1, g, (r0, r1)) in enumerate(gl):
        segs = _runs(g.any(1), min_gap=0)
        if len(segs) == 2 and (r1 - r0) < 0.6 * H and (x1 - x0) >= 6:
            eq = i
    return [] if eq is None else gl[eq + 1:]


def _norm(g, rows, H):
    """Place glyph in a fixed-height canvas keeping vertical position (so '.', '-' and digits differ)."""
    canvas = np.zeros((H, g.shape[1]), np.float32)
    canvas[:, :] = g
    im = Image.fromarray((canvas * 255).astype(np.uint8)).resize(G, Image.BILINEAR)
    return np.asarray(im, np.float32) / 255


def glyph_vectors(path):
    ink = _box(Image.open(path))
    out = []
    for r0, r1 in _lines(ink):
        line = ink[max(r0 - 2, 0):r1 + 2]
        out.append([_norm(g, rr, line.shape[0]) for _, _, g, rr in _value_glyphs(line)])
    return out


KNOWN = {  # file -> values as printed (by eye)
    "WPC_20250315_d1.png": ["0.341", "0.143", "0.732", "0.957", "nan"],
    "WPC_20250313_d1.png": ["0.127", "0.368", "0.713", "nan", "nan"],
    "WPC_20250505_d1.png": ["0.016", "0.054", "0.09", "nan", "nan"],
    "WPC_20250626_d1.png": ["0.05", "0.085", "0.133", "nan", "nan"],
    "WPC_20250719_d1.png": ["0.111", "0.044", "0.192", "nan", "nan"],
    "WPC_20250812_d1.png": ["0.052", "0.052", "0.235", "nan", "nan"],
    "WPC_20250826_d1.png": ["0.029", "0.043", "0.065", "nan", "nan"],
    "WPC_20250906_d1.png": ["0.026", "0.041", "0.0", "nan", "nan"],
    "WPC_20251007_d1.png": ["0.137", "0.121", "0.32", "nan", "nan"],
    "WPC_20260928_d1.png": ["-0.187", "0.12", "0.155", "0.04", "nan"],
    "CSU_UFVS_20260928_d1.png": ["0.096", "0.17", "0.287", "nan", "nan"],
    "CSU_UFVS_20260929_d2.png": ["0.181", "0.095", "0.309", "0.46", "nan"],
    "CSU_UFVS_20260930_d3.png": ["0.141", "0.115", "0.323", "nan", "nan"],
}
TEMPLATES = C.PROCESSED / "site_glyph_templates.npz"


def build_templates():
    bank = {}
    for name, vals in KNOWN.items():
        g = glyph_vectors(SITE / name)
        for line, v in zip(g, vals):
            if len(line) != len(v):
                print(f"  skip {name} {v}: {len(line)} glyphs")
                continue
            for ch, vec in zip(v, line):
                bank.setdefault(ch, []).append(vec)
    chars = sorted(bank)
    np.savez_compressed(TEMPLATES, chars=np.array(chars), vecs=np.stack([np.mean(bank[c], 0) for c in chars]))
    print("templates:", {c: len(bank[c]) for c in chars})


def read(path):
    z = np.load(TEMPLATES)
    chars, T = list(z["chars"]), z["vecs"].reshape(len(z["chars"]), -1)
    vals = []
    for line in glyph_vectors(path):
        s = ""
        for vec in line:
            d = ((T - vec.ravel()) ** 2).sum(1)
            s += chars[int(np.argmin(d))]
        vals.append(s)
    vals += [""] * (5 - len(vals))
    out = {}
    for f, s in zip(FIELDS, vals):
        out[f] = float(s) if re.fullmatch(r"-?\d+(\.\d+)?", s) else np.nan
        out[f + "_raw"] = s
    return out


def validate():
    bad = 0
    for name, vals in KNOWN.items():
        got = read(SITE / name)
        g = [got[f + "_raw"] for f in FIELDS]
        if g != vals:
            bad += 1
            print(f"  MISMATCH {name}: read {g} expected {vals}")
    print(f"validation: {len(KNOWN) - bad}/{len(KNOWN)} images read exactly")
    return bad == 0


def read_all():
    rows = []
    for p in sorted(SITE.glob("*_d[123].png")):
        m = re.match(r"(.+)_(\d{8})_d(\d)\.png", p.name)
        r = read(p)
        rows.append(dict(product=m.group(1), valid=int(m.group(2)), day=int(m.group(3)),
                         **{k: v for k, v in r.items() if not k.endswith("_raw")},
                         bss_raw=r["BSS_raw"]))
    df = pd.DataFrame(rows)
    df.to_csv(C.PROCESSED / "site_scores.csv", index=False)
    print(df.groupby(["product", "day"]).BSS.agg(["count", "mean", "median"]).round(3).to_string())
    print("unreadable BSS:", df.BSS.isna().sum(), "of", len(df))


if __name__ == "__main__":
    {"templates": build_templates, "validate": validate, "all": read_all}[sys.argv[1]]()
