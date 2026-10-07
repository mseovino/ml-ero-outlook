"""50/50 blend of the Days 1-5 v2 and v3 forward models; verify vs UFVS (2025) with WPC Days 1-5 for comparison."""
import subprocess
import sys

import pandas as pd

from ero import config as C, verify

k = ["init", "day", "iy", "ix"]
a = pd.read_parquet(C.PROCESSED / "v3" / "v2_forward_d15_pred.parquet")
b = pd.read_parquet(C.PROCESSED / "v3_d15" / "test_pred.parquet")[k + ["prob"]].rename(columns={"prob": "p3"})
m = a.merge(b, on=k)
print(f"v2 {len(a):,} v3 {len(b):,} matched {len(m):,}; rows by day:", m.groupby("day").size().to_dict())
m["prob"] = 0.5 * m.prob + 0.5 * m.p3
out = C.PROCESSED / "v3_d15" / "blend_pred.parquet"
m.drop(columns="p3").to_parquet(out)
verify.run(truth="ufvs", path=out, tag="_blend_d15_test2025")
verify.run(truth="ufvs", path=out, tag="_blend_d15_test2025_warm", months=[5, 6, 7, 8, 9])
r = subprocess.run([sys.executable, "-m", "scripts.robustness", str(out)], capture_output=True, text=True, cwd=C.ROOT)
(C.OUTPUT / "robustness_blend_d15_test2025.txt").write_text(r.stdout + r.stderr, encoding="utf-8")
print(r.stdout)
