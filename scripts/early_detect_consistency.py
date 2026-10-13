"""Section 33a: run-to-run consistency rule for the first guess (FGB = v2.0 base Days 1-3, v1.2 base Days 4-5, Model B
HIGH gate), scored with the section-33 event scorecard from the cached out-of-sample predictions.
    V2A_TAG=2run python -m scripts.early_detect_consistency      -> output/early_detect_consistency.txt
"""
import numpy as np

from ero import config as C
from scripts import early_detect as E


def fgb(f):
    if not f:
        return None
    g = f[0]
    return g.get("FG-v20", g.get("FG-v12"))


def consistent(cur, prev):
    out = cur.copy()
    for lv, low in ((0.40, 0.39), (0.25, 0.24)):
        ok = E.near(prev >= lv)
        out = np.where((out >= lv) & ~ok, np.minimum(out, low), out)
    return out


def main():
    stats, first, cands, rows_by_v, run = E.phase_b(run_default=False)
    stats.clear(); first.clear()

    def extra(f, d, fc):
        cur = fgb(f)
        if cur is None:
            return {}
        out = {"FGB": cur}
        prev = fgb(fc.get(d + 1)) if d in (2, 3, 4) else None
        out["FGB+consistency"] = consistent(cur, prev) if prev is not None else cur
        return out
    run(["FGB", "FGB+consistency", "WPC"], extra)
    lines, score = E.report(stats, first, ["FGB", "FGB+consistency", "WPC"])
    far = {c: np.mean([stats[(c, 0.40, d)][2] / max(stats[(c, 0.40, d)][3], 1) for d in (2, 3, 4)]) for c in ("FGB", "FGB+consistency")}
    adopt = score["FGB+consistency"] >= score["FGB"] * 0.99 and far["FGB+consistency"] < far["FGB"]
    lines.append(f"\nMDT FAR Days 2-4: FGB {far['FGB']:.3f} -> consistency {far['FGB+consistency']:.3f}; weighted CSI "
                 f"{score['FGB']:.4f} -> {score['FGB+consistency']:.4f} -> {'ADOPT' if adopt else 'do not adopt'} (section 33a)")
    (C.OUTPUT / "early_detect_consistency.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
