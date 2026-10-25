"""Step 2 of the base ablation plan: time one baseline retrain of the deployed v1.0 base (v10_13) and check it
reproduces. Everything is written under data/processed/ablation/<run>/ -- models/, output/ and the live tables are
never touched (C.MODELS / C.OUTPUT are redirected inside each child process).

    python -m scripts.time_retrain train v2|v3 [run]      one half, on the saved training tables
    python -m scripts.time_retrain compare [run]          hashes, prediction diffs and 2025 scores vs deployed

Each half runs in its own process; at exit it records wall time, peak working set (Windows) and output sizes.
"""
import ctypes
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from ero import config as C

ROOT = C.PROCESSED / "ablation"
DEPLOYED = {"v2": ("ero_v2_forward_2024cal.txt", "features_v2_forward_2024cal.json", "v3/v2_forward_2024cal_pred.parquet"),
            "v3": ("ero_v3_forward.txt", "features_v3.json", "v3/test_pred.parquet")}


def inputs(half):
    """The files this half actually trained on (env overrides from scripts.ablation57, else the deployed ones)."""
    if half == "v2":
        return [Path(os.environ["ERO_DATASET_PATH"]), Path(os.environ.get("ERO_LABELS_PATH", C.PROCESSED / "labels_2024cal.npz"))]
    v3dir = Path(os.environ.get("ERO_ABL_V3_DIR", C.PROCESSED / "v3"))
    return [v3dir / f"{n}.parquet" for n in ("train", "valid", "test")] +            [Path(os.environ.get("ERO_LABELS3_PATH", C.PROCESSED / "labels3.npz"))]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def peak_mb():
    class PMC(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + \
                   [(n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                                   "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                                                   "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
    c = PMC()
    c.cb = ctypes.sizeof(PMC)
    k32 = ctypes.WinDLL("kernel32")
    k32.GetCurrentProcess.restype = ctypes.c_void_p  # pseudo-handle -1: must not be truncated to a 32-bit int
    f = ctypes.WinDLL("psapi").GetProcessMemoryInfo
    f.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
    assert f(k32.GetCurrentProcess(), ctypes.byref(c), c.cb), "GetProcessMemoryInfo failed"
    return c.PeakWorkingSetSize / 2**20, c.PeakPagefileUsage / 2**20


def train(half, run):
    out = ROOT / run
    out.mkdir(parents=True, exist_ok=True)
    C.MODELS = out  # redirect every save in this process
    C.OUTPUT = out
    t0 = time.time()
    if half == "v2":
        os.environ.setdefault("ERO_DATASET_PATH", str(C.PROCESSED / "dataset_2024cal.parquet"))  # ablation: its own table
        os.environ["ERO_V2FWD_TAG"] = "_2024cal"
        from scripts import v2_forward as m
        m.OUT = out / "v2_pred.parquet"
        if os.environ.get("ERO_V2_OCT7_PARAMS") == "1":  # the deployed file predates the explicit seed parameters
            for k in ("seed", "bagging_seed", "feature_fraction_seed"):
                m.PARAMS.pop(k)
        m.main()
        files = ["ero_v2_forward_2024cal.txt", "features_v2_forward_2024cal.json", "v2_pred.parquet"]
    else:
        from ero import train3 as m
        m.MODEL_PATH, m.FEATS_PATH, m.PRED_PATH = out / "ero_v3_forward.txt", out / "features_v3.json", out / "v3_pred.parquet"
        v3dir = Path(os.environ.get("ERO_ABL_V3_DIR", C.PROCESSED / "v3"))  # section 57: a config's own tables
        m.TRAIN_PATH, m.VALID_PATH, m.TEST_PATH = v3dir / "train.parquet", v3dir / "valid.parquet", v3dir / "test.parquet"
        m.train(drop=tuple(filter(None, os.environ.get("ERO_ABL_DROP", "").split(","))))
        t1 = time.time()
        m.predict_test()
        print(f"v3 predict {time.time() - t1:.0f}s", flush=True)
        files = ["ero_v3_forward.txt", "features_v3.json", "v3_pred.parquet"]
    wall = time.time() - t0
    ws, pf = peak_mb()
    rec = {"half": half, "wall_s": round(wall), "peak_working_set_mb": round(ws), "peak_commit_mb": round(pf),
           "threads": os.cpu_count(), "outputs": {f: {"bytes": (out / f).stat().st_size, "sha256": sha(out / f)} for f in files},
           "inputs": {str(f): {"bytes": f.stat().st_size, "sha256": sha(f)} for f in inputs(half)}}
    (out / f"timing_{half}.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1), flush=True)


def compare(run):
    import numpy as np
    import pandas as pd
    out = ROOT / run
    models = Path(__file__).resolve().parents[1] / "models"
    for half, (mod, feats, pred) in DEPLOYED.items():
        new = {"v2": ("ero_v2_forward_2024cal.txt", "features_v2_forward_2024cal.json", "v2_pred.parquet"),
               "v3": ("ero_v3_forward.txt", "features_v3.json", "v3_pred.parquet")}[half]
        if not (out / new[0]).exists():
            continue
        print(f"== {half}")
        print(f"  model file identical: {sha(models / mod) == sha(out / new[0])}; "
              f"features identical: {(models / feats).read_text().split() == (out / new[1]).read_text().split()}")
        a, b = pd.read_parquet(C.PROCESSED / pred), pd.read_parquet(out / new[2])
        same_rows = len(a) == len(b) and (a[["init", "day", "iy", "ix"]].to_numpy() == b[["init", "day", "iy", "ix"]].to_numpy()).all()
        d = np.abs(a.prob.to_numpy() - b.prob.to_numpy()) if same_rows else None
        print(f"  2025 test rows aligned: {same_rows}" + (f"; |dprob| max {d.max():.2e}, mean {d.mean():.2e}, "
                                                          f"cells changing 5/15/40% category "
                                                          f"{sum(int(((a.prob >= t) != (b.prob >= t)).sum()) for t in (.05, .15, .40))}"
                                                          if d is not None else ""))
        for name, p in (("deployed", a), ("retrained", b)):
            y = p.label.to_numpy()
            bs = np.mean((p.prob - y) ** 2)
            ref = np.mean((y.mean() - y) ** 2)
            print(f"  {name:9s} BSS vs base rate {1 - bs / ref:.5f}  mean prob {p.prob.mean():.5f}")
    for f in sorted(out.glob("timing_*.json")):
        r = json.loads(f.read_text())
        print(f"{r['half']}: {r['wall_s']/60:.1f} min, peak working set {r['peak_working_set_mb']/1024:.1f} GB, "
              f"peak commit {r['peak_commit_mb']/1024:.1f} GB")


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "repro_base")
    else:
        compare(sys.argv[2] if len(sys.argv) > 2 else "repro_base")
