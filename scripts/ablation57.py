"""Section 57 base ablation driver. Everything goes to data/processed/ablation/<cfg>/; models/, the live tables and the
deployed base files are only read.

    python -m scripts.ablation57 tables <cfg>    rebuild what the config changes (C0chk = rebuild of the deployed tables)
    python -m scripts.ablation57 check0          C0chk tables / labels / climatologies vs the deployed ones
    python -m scripts.ablation57 train <cfg>     v2 + v3 halves (v2 with the Oct 7 parameters)
    python -m scripts.ablation57 base <cfg>      2025 + 2026 base files (Days 1-3 replaced, rows exactly as v10)
    python -m scripts.ablation57 stack <cfg>     recursive stack evaluation (scripts.recursive_stack, base abl_<cfg>)

Configs: C0 deployed (no rebuild, deployed models), C1 PWAT by valid month, C2 2009 report-only days (v3 labels),
C3 no lat/lon, C4 = C1 + C2 + C3; C0chk = deployed recipe rebuilt (reproducibility of the table pipeline).
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from ero import config as C

ROOT = C.PROCESSED / "ablation"
PY = sys.executable
# what each config rebuilds / changes
CFG = {
    "C0chk": dict(v2_table=True, v3_labels=True, v3_tables=True, pwat=False, report_only=False, drop=()),
    "C1": dict(v2_table=True, v3_labels=False, v3_tables=True, pwat=True, report_only=False, drop=()),
    "C2": dict(v2_table=False, v3_labels=True, v3_tables=True, pwat=False, report_only=True, drop=()),
    "C3": dict(v2_table=False, v3_labels=False, v3_tables=False, pwat=False, report_only=False, drop=("lat", "lon")),
    "C4": dict(v2_table="C1", v3_labels=True, v3_tables=True, pwat=True, report_only=True, drop=("lat", "lon")),
}
DEPLOYED = dict(v2_table=C.PROCESSED / "dataset_2024cal.parquet", v2_clim=C.MODELS / "pwat_clim_2024cal.npz",
                v3_labels=C.PROCESSED / "labels3.npz", v3_clim=C.MODELS / "pwat_clim3_forward.npz",
                v3_dir=C.PROCESSED / "v3")


def paths(cfg):
    """Inputs a config trains on (its own rebuilds, else the deployed files)."""
    c, d = CFG[cfg], ROOT / cfg
    v2src = ROOT / c["v2_table"] if isinstance(c["v2_table"], str) else d if c["v2_table"] else None
    return dict(v2_table=(v2src / "dataset_v2.parquet") if v2src else DEPLOYED["v2_table"],
                v2_clim=(v2src / "pwat_clim_v2.npz") if v2src else DEPLOYED["v2_clim"],
                v3_labels=(d / "labels3.npz") if c["v3_labels"] else DEPLOYED["v3_labels"],
                v3_clim=(d / "pwat_clim3.npz") if c["v3_tables"] else DEPLOYED["v3_clim"],
                v3_dir=d if c["v3_tables"] else DEPLOYED["v3_dir"])


def env_for(cfg):
    c, p = CFG[cfg], paths(cfg)
    e = dict(os.environ, PYTHONIOENCODING="utf-8", ERO_LEAD_DAYS="1,2,3", ERO_ELEV_MAX_FH="84",
             ERO_PWAT_VALID_MONTH="1" if c["pwat"] else "0", ERO_LABELS3_REPORT_ONLY="1" if c["report_only"] else "0",
             ERO_LABELS_PATH=str(C.PROCESSED / "labels_2024cal.npz"), ERO_CLIM_END="20240531",
             ERO_DATASET_PATH=str(p["v2_table"]), ERO_CLIM_PATH=str(p["v2_clim"]),
             ERO_LABELS3_PATH=str(p["v3_labels"]), ERO_CLIM3_PATH=str(p["v3_clim"]))
    e.pop("ERO_WPC_PATH", None)
    return e


def sh(cmd, env, log):
    t0 = time.time()
    print(f"== {' '.join(cmd)}", flush=True)
    with open(log, "a", encoding="utf-8") as f:
        r = subprocess.run(cmd, cwd=C.ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
    print(f"   exit {r.returncode} ({time.time() - t0:.0f}s)", flush=True)
    if r.returncode:
        raise SystemExit(f"FAILED: {' '.join(cmd)} (see {log})")


def tables(cfg):
    c, d = CFG[cfg], ROOT / cfg
    d.mkdir(parents=True, exist_ok=True)
    env, log = env_for(cfg), d / "tables.log"
    if c["v2_table"] is True:
        sh([PY, "-u", "-m", "ero", "dataset"], env, log)
    if c["v3_labels"] or c["v3_tables"]:
        sh([PY, "-u", "-m", "scripts.ablation57", "_v3tables", cfg], env, log)


def _v3tables(cfg):
    """In a child with the config's environment: labels (same scale as deployed), PWAT climatology, tables."""
    import numpy as np
    from ero import dataset3, labels3
    from scripts import run_v3 as R
    c, d = CFG[cfg], ROOT / cfg
    if c["v3_labels"]:
        scale = eval(str(np.load(DEPLOYED["v3_labels"])["scale"]))  # the scale the deployed labels were built with
        labels3.build(R.FIT_START, R.TEST_END, scale)
    clim = dataset3.build_climatology(R.FIT_START, R.FIT_END)
    for name, a, b, nk in (("train", R.FIT_START, R.TRAIN_END, 0.2), ("valid", R.VALID_START, R.FIT_END, 0.2),
                           ("test", R.TEST_START, R.TEST_END, 1.0)):
        n = dataset3.build(a, b, d / f"{name}.parquet", clim, neg_keep=nk)
        print(f"{name}: {n:,} rows", flush=True)


def check0():
    """C0chk rebuilt with the deployed recipe must equal the deployed files (content, not bytes)."""
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    d = ROOT / "C0chk"
    for a, b in ((DEPLOYED["v2_clim"], d / "pwat_clim_v2.npz"), (DEPLOYED["v3_clim"], d / "pwat_clim3.npz")):
        za, zb = np.load(a), np.load(b)
        print(f"{b.name}: max |diff| " + ", ".join(f"{k} {np.nanmax(np.abs(za[k] - zb[k])):.2e}" for k in ("mean", "std")))
    la, lb = np.load(DEPLOYED["v3_labels"]), np.load(d / "labels3.npz")
    print(f"labels3: dates equal {np.array_equal(la['dates'], lb['dates'])}, grids equal {np.array_equal(la['labels'], lb['labels'])}")
    pairs = [(DEPLOYED["v2_table"], d / "dataset_v2.parquet")] + \
            [(DEPLOYED["v3_dir"] / f"{n}.parquet", d / f"{n}.parquet") for n in ("train", "valid", "test")]
    for a, b in pairs:
        fa, fb = pq.ParquetFile(a), pq.ParquetFile(b)
        same_schema = fa.schema_arrow.names == fb.schema_arrow.names
        rows = (fa.metadata.num_rows, fb.metadata.num_rows)
        diff = 0.0
        if same_schema and rows[0] == rows[1]:
            for g in range(fa.num_row_groups) if fa.num_row_groups == fb.num_row_groups else []:
                x, y = fa.read_row_group(g).to_pandas(), fb.read_row_group(g).to_pandas()
                num = x.select_dtypes("number").columns
                diff = max(diff, float(np.nanmax(np.abs(x[num].to_numpy(float) - y[num].to_numpy(float)))))
                assert np.array_equal(np.isnan(x[num].to_numpy(float)), np.isnan(y[num].to_numpy(float))), f"{b.name} NaN pattern"
            if fa.num_row_groups != fb.num_row_groups:
                diff = float("nan")
        print(f"{b.name}: schema equal {same_schema}, rows {rows[0]:,} vs {rows[1]:,}, max |diff| {diff:.2e}")


def train(cfg):
    c, d, p = CFG[cfg], ROOT / cfg, paths(cfg)
    d.mkdir(parents=True, exist_ok=True)
    env = dict(env_for(cfg), ERO_V2_OCT7_PARAMS="1", ERO_V2_DROP=",".join(c["drop"]), ERO_ABL_V3_DIR=str(p["v3_dir"]),
               ERO_ABL_DROP=",".join(c["drop"]))
    for half in ("v2", "v3"):
        sh([PY, "-u", "-m", "scripts.time_retrain", "train", half, cfg], env, d / f"train_{half}.log")


def base(cfg):
    """2025: 0.5 (v2 + v3) test predictions; 2026: scripts.predict_base_2026 workers with this config's models.
    Days 1-3 probabilities replace the deployed v10 ones on identical rows (Days 4-5 untouched)."""
    import numpy as np
    import pandas as pd
    from scripts import fit_v12
    d = ROOT / cfg
    K = ["init", "day", "iy", "ix"]
    a2, a3 = pd.read_parquet(d / "v2_pred.parquet"), pd.read_parquet(d / "v3_pred.parquet")
    assert (a2[K].to_numpy() == a3[K].to_numpy()).all()
    b25 = fit_v12.base_2025("v10").reset_index(drop=True)
    m = (b25.day <= 3).to_numpy()
    assert (b25.loc[m, K].to_numpy() == a3[K].to_numpy()).all(), "2025 rows differ from the deployed base"
    b25.loc[m, "prob"] = (0.5 * a2.prob.to_numpy() + 0.5 * a3.prob.to_numpy()).astype(b25.prob.dtype)
    b25.to_parquet(d / "base_2025.parquet")
    env = env_for(cfg)
    env.pop("ERO_ELEV_MAX_FH")  # 2026 predictions use the live convention (all hours), exactly as C0's base_2026_v10
    sh([PY, "-u", "-m", "scripts.ablation57", "_base2026", cfg], env, d / "base.log")
    print(f"base files -> {d}", flush=True)


def _abl_sets(cfg):
    d, p = ROOT / cfg, paths(cfg)
    return dict(v2=(str(d / "ero_v2_forward_2024cal.txt"), str(d / "features_v2_forward_2024cal.json"), str(p["v2_clim"])),
                v3=(str(d / "ero_v3_forward.txt"), str(d / "features_v3.json"), str(p["v3_clim"])))


def _abl_init(cfg, plan):
    """Worker initializer (Windows spawns fresh processes: the parent's SETS entry does not reach them)."""
    from scripts import predict_base_2026 as P
    P.SETS["abl"] = _abl_sets(cfg)
    P._init_worker(plan)


def _base2026(cfg):
    import datetime as dt
    from concurrent.futures import ProcessPoolExecutor
    import numpy as np
    import pandas as pd
    from scripts import predict_base_2026 as P
    from ero import gefs, gefs3
    d, p = ROOT / cfg, paths(cfg)
    plan = {1: "abl", 2: "abl", 3: "abl"}
    dep = pd.read_parquet(C.PROCESSED / "base_2026_v10.parquet")
    inits = sorted(dep.init.unique())
    inits = [dt.datetime(i // 10000, i // 100 % 100, i % 100) for i in inits]
    out = []
    with ProcessPoolExecutor(4, initializer=_abl_init, initargs=(cfg, plan)) as ex:
        for k, r in enumerate(ex.map(P.one, inits), 1):
            if r is not None:
                out.append(r)
            if k % 50 == 0:
                print(f"  {k}/{len(inits)} inits", flush=True)
    new = pd.concat(out, ignore_index=True)
    K = ["init", "day", "iy", "ix"]
    m = (dep.day <= 3).to_numpy()
    mg = dep.loc[m, K].reset_index().merge(new[K + ["prob"]], on=K, how="left")
    assert len(mg) == m.sum() and mg.prob.notna().all(), "2026 Days 1-3 rows missing in the config predictions"
    dep.loc[mg["index"].to_numpy(), "prob"] = mg.prob.to_numpy().astype(dep.prob.dtype)
    dep.to_parquet(d / "base_2026.parquet")
    print(f"2026: {m.sum():,} Day 1-3 rows replaced", flush=True)


def stack(cfg):
    d = ROOT / cfg
    sh([PY, "-u", "-m", "scripts.recursive_stack", "--base", f"abl_{cfg}"], dict(os.environ, PYTHONIOENCODING="utf-8"),
       d / "stack.log")


if __name__ == "__main__":
    step, args = sys.argv[1], sys.argv[2:]
    {"tables": tables, "_v3tables": _v3tables, "check0": lambda: check0(), "train": train, "base": base,
     "_base2026": _base2026, "stack": stack}[step](*args)
