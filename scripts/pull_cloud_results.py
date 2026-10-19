"""Copy the cloud's recent nightly results into this checkout (git only; the cloud force-pushes them to the
"results" branch: last 5 inits of output/live, modelb_shadow, impact_shadow, scores_v2.csv, new HREF captures).

Never overwrites an existing local file unless --overwrite (during the laptop/cloud parallel period the laptop's own
archive stays authoritative; --compare reports grids that differ instead of copying).
    python -m scripts.pull_cloud_results [--overwrite] [--compare]
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from ero import config as C


def git(*a, cwd=C.ROOT):
    return subprocess.run(["git", *a], cwd=cwd, check=True, capture_output=True).stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--compare", action="store_true")
    args = ap.parse_args()
    git("fetch", "-q", "origin", "results")
    names = git("ls-tree", "-r", "--name-only", "origin/results").decode().split()
    print("cloud results:", git("log", "-1", "--format=%s", "origin/results").decode().strip())
    new = same = differ = kept = 0
    for n in names:
        dst = C.ROOT / n
        blob = git("show", f"origin/results:{n}")
        if dst.exists():
            if args.compare and n.endswith(".npz"):
                with tempfile.TemporaryDirectory() as t:
                    (Path(t) / "c.npz").write_bytes(blob)
                    a, b = np.load(dst, allow_pickle=True), np.load(Path(t) / "c.npz", allow_pickle=True)
                    bad = [k for k in a.files if k not in b.files or a[k].shape != b[k].shape or
                           (a[k].dtype.kind == "f" and np.nanmax(np.abs(a[k] - b[k]), initial=0) > 1e-6)]
                    a.close(); b.close()
                if bad:
                    differ += 1
                    print(f"  differs: {n} {bad}")
                else:
                    same += 1
            if not args.overwrite:
                kept += 1
                continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(blob)
        new += 1
    print(f"copied {new}, kept existing {kept}" + (f"; compared .npz: {same} same, {differ} differ" if args.compare else ""))


if __name__ == "__main__":
    main()
