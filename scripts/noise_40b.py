"""Noise check for section 40b (2026-10-15, user OK): is the weighted event CSI difference (.3290 -> .3283 on v2w)
within day-to-day noise? Per-valid-day event counts for the current first guess and +D (same cached arrays as 40b),
then a 14-day block bootstrap of the weighted CSI difference; plus the standing standard's monsoon guard (G5).
    V2A_TAG=2run python -m scripts.noise_40b   -> output/noise_40b.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ero import config as C

REPORT = C.OUTPUT / "noise_40b.txt"
PATHS = {"current": C.PROCESSED / "early_detect_preds_s40b_current.npz", "+D": C.PROCESSED / "early_detect_preds_s40b_D.npz"}


def per_day(args):
    """{valid: {(level, day): [hits, nobs, fa, nfc]}} for one cache file (first guess = base + gate + small-area rule)."""
    name, path = args
    from scripts import early_detect as E
    from scripts.early_detect_consistency import fgb
    from scripts.early_detect_smallarea import small_rule
    E.CACHE = path
    stats, first, cands, rows_by_v, run = E.phase_b(run_default=False)
    allrows = dict(rows_by_v)

    def extra(f, dd, fc):
        cur = fgb(f)
        return {} if cur is None else {"FG": small_rule(cur)}
    out = {}
    for v, row in allrows.items():
        rows_by_v.clear()
        rows_by_v[v] = row
        stats.clear(); first.clear()
        run(["FG"], extra)
        out[v] = {(lv, d): list(s) for (c, lv, d), s in stats.items() if c == "FG"}
    return name, out


def wcsi(days, D):
    from scripts.early_detect import LEVELS, WEIGHTS
    agg = {}
    for v in days:
        for k, s in D[v].items():
            a = agg.setdefault(k, [0, 0, 0, 0])
            for i in range(4):
                a[i] += s[i]
    wsum = wtot = 0.0
    for lv in LEVELS:
        for d in (1, 2, 3):
            h, n, fa, nf = agg.get((lv, d), [0, 0, 0, 0])
            if n >= 10 and lv in WEIGHTS:
                wsum += WEIGHTS[lv] * h / max(h + (n - h) + fa, 1)
                wtot += WEIGHTS[lv]
    return wsum / wtot if wtot else float("nan")


def main():
    from scripts.doctrine_gate import west_summer_pod
    from scripts.early_detect import CACHE
    from scripts.truth_v2w_maps import truth_labels
    assert C.TRUTH == "ufvs_v2w_masked"
    with ProcessPoolExecutor(2) as ex:
        R = dict(ex.map(per_day, list(PATHS.items())))
    days = sorted(set(R["current"]) & set(R["+D"]))
    a, b = wcsi(days, R["current"]), wcsi(days, R["+D"])
    lines = [f"Section 40b noise check (truth v2w): {len(days)} valid days; weighted CSI current {a:.4f}, +D {b:.4f}, diff {b - a:+.4f}"]
    rng = np.random.default_rng(0)
    blocks = [days[i:i + 14] for i in range(0, len(days), 14)]
    diffs = []
    for _ in range(1000):
        pick = [d for k in rng.integers(0, len(blocks), len(blocks)) for d in blocks[k]]
        diffs.append(wcsi(pick, R["+D"]) - wcsi(pick, R["current"]))
    diffs = np.array(diffs)
    lines.append(f"14-day block bootstrap of the difference: 90% interval [{np.percentile(diffs, 5):+.4f}, {np.percentile(diffs, 95):+.4f}], "
                 f"P(+D worse) {np.mean(diffs < 0):.0%}, standard deviation {diffs.std():.4f}")
    z = np.load(CACHE)
    _, U = truth_labels("ufvs_v2w_masked", z)
    g5 = {k: west_summer_pod(np.load(p)["p_v20"], z, U) for k, p in PATHS.items()}
    lines.append("Standing-standard G5 (WEST Jun-Sep 15% event POD, v2w): " + ", ".join(f"{k} {p:.3f} (n={n})" for k, (p, n) in g5.items()) +
                 f" -> {'pass' if g5['+D'][0] >= 0.95 * g5['current'][0] else 'FAIL'}")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
