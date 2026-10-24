"""Recursive expanding-window evaluation of the live v2.0 stack (HFA + urban), base ablation plan step 2.

Live, the stack, its capped calibration map and the low-rate maps were fitted once on all labelled data (LOMO for the
backtests). Here every piece is refitted month by month using only what would have existed then:
  * cutoff for scored init month M = (first init of M) - LAG days on the valid date: UFVS is final at valid + 5 days
    (section 21), so a label is usable from the run on valid + 6;
  * stack (one logistic per lead day, as live) fitted on rows with valid <= cutoff;
  * calibration (cal="recursive"): the capped map is fitted on this run's own earlier recursive raw predictions with
    valid <= cutoff, never on in-sample or LOMO output; months before SEED months of raw predictions exist are not scored;
    cal="window" (sensitivity): capped map on leave-one-month-out raw predictions inside the past window only;
  * low-rate maps (R-east regional, official labels; WEST Oct-May seasonal, v2w labels) fitted on the earlier recursive
    raw predictions with valid <= cutoff passed through this month's calibration map (as live, where maps are fitted on
    the predictions the calibration used), applied to month M exactly as live (regional, then seasonal, lower only).
Chronology is asserted for every month and lead (train valid <= cutoff < test init; calibration/map rows likewise).
Fixed rules (regime thresholds, HIGH gate, G-conv, small-area rule) stay as deployed; their constants were chosen on
data that overlaps the scored months -- a stated limitation, identical for every base configuration.

    python -m scripts.recursive_stack [--base v10] [--cal recursive|window] [--months 202601,202602,...]
Output: data/processed/ablation/recursive_<base>_<cal>.npz (full cache length: raw, cal, final, fit month) + log.
"""
import argparse
import datetime as dt
import json
import os

os.environ.setdefault("V2A_TAG", "2run")

import numpy as np

from ero import config as C

LAG = 6
FIRST_RECURSIVE = 202601  # Jul-Dec 2025 = stack training burn-in, never predicted recursively
SEED = 3  # recursive months of raw predictions needed before the calibration map (and scoring) starts
COOL = [10, 11, 12, 1, 2, 3, 4, 5]
OUT = C.PROCESSED / "ablation"


def design(base="v10"):
    """The live HFA + urban design matrix, built exactly as scripts/hfa.fit(urban=True)."""
    from scripts import fit_v12, fit_v20, hfa
    from scripts import fit_v20 as F20
    from scripts.early_detect import CACHE
    from scripts.fit_v12_addons import addon_matrix
    z = np.load(CACHE)
    df, Xc = fit_v12.load(base)
    assert (df.init.values == z["init"]).all()
    A, _, _ = addon_matrix(df)
    X = np.hstack([Xc, A, fit_v20.v20_matrix(df), hfa.extra_columns(df)])
    off = Xc.shape[1] + A.shape[1]
    X = np.hstack([X, hfa.urban_columns(df.iy.values, df.ix.values, X[:, off + F20.NAMES.index("r_aifs_pk6")],
                                        X[:, off + F20.NAMES.index("r_ag_pk6")])])
    return df, X, z["label"].astype(float), np.isfinite(z["p_v20"])


def ymd(i):
    return dt.date(i // 10000, i // 100 % 100, i % 100)


def cutoff(month):
    first = dt.date(month // 100, month % 100, 1)
    return int(f"{first - dt.timedelta(days=LAG):%Y%m%d}")


def run(base="v10", cal="recursive", months=None, check_full=False):
    from scripts import fit_v12
    from scripts.cap_calibration import capped_map
    from scripts.early_detect import CACHE
    from scripts.lowrate_cal import EAST, apply_map, fit_map, regime
    from scripts.ne_analogs import frame
    from scripts.stack_alternatives import lr_fit
    from scripts.truth_v2w_maps import truth_labels
    fit = lr_fit(1.0)
    df, X, y, ok = design(base)
    init, valid, day = df.init.to_numpy(), df.valid.to_numpy(), df.day.to_numpy()
    imonth = init // 100
    if check_full:  # the design reproduces the deployed stack when fitted on everything (fit-period rows)
        live = json.loads((C.MODELS / "stack_v20_hfa_u_2run.json").read_text())
        for d in (1, 2, 3):
            m = (day == d) & (init <= fit_v12.FIT_END)
            fit_v12.rng = np.random.default_rng(0)
            # hfa.fit draws the LOMO folds first (same rng); reproduce via its preds call order
            from scripts import fit_v20
            fit_v20.fit = fit
            fit_v20.preds(X, y, df, d, True)
            lr = fit(X[day == d], y[day == d])
            dc = np.max(np.abs(np.array(live["days"][str(d)]["coef"]) - lr.coef_[0]))
            print(f"  full-fit check day {d}: max |coef - deployed| {dc:.2e}", flush=True)
    months = months or sorted(m for m in np.unique(imonth) if m >= FIRST_RECURSIVE)
    raw, pc, fin = (np.full(len(df), np.nan) for _ in range(3))
    fitm = np.zeros(len(df), np.int32)
    fr = frame()  # map rows (day <= 3, finite cached v2.0), k = cache row
    yw, _ = truth_labels("ufvs_v2w_masked", np.load(CACHE))
    scramble = int(os.environ.get("ERO_REC_SCRAMBLE_AFTER", "0"))
    if scramble:  # leak test: labels after this valid date replaced by noise; months with cutoff <= it must not change
        g = np.random.default_rng(1)
        s = valid > scramble
        y = y.copy(); y[s] = g.random(s.sum()) < 0.3
        yw = yw.copy(); yw[s] = g.random(s.sum()) < 0.3
        fr["label"] = y[fr.k.values]
        tag_extra = f"_scramble{scramble}"
    else:
        tag_extra = ""
    reg_rows = {d: fr[fr.day == d] for d in (1, 2, 3)}
    log = []
    for M in months:
        c = cutoff(M)
        for d in (1, 2, 3):
            tr = (day == d) & (valid <= c) & ok
            te = (day == d) & (imonth == M) & ok
            if not te.any():
                continue
            assert valid[tr].max() <= c < init[te].min(), f"chronology {M} day {d}"
            fit_v12.rng = np.random.default_rng(0)
            lr = fit(X[tr], y[tr])
            raw[te] = lr.predict_proba(X[te])[:, 1]
            fitm[te] = M
            # calibration rows: strictly before the cutoff
            if cal == "recursive":
                cr = (day == d) & (valid <= c) & np.isfinite(raw) & (imonth < M)
                seeded = len(np.unique(imonth[cr])) >= SEED
                if seeded:
                    cx, cy = capped_map(raw[cr], y[cr], valid[cr])[1]
            else:
                mo = valid[tr] // 100
                oof = np.zeros(tr.sum())
                Xt, yt = X[tr], y[tr]
                for mm in np.unique(mo):
                    a, b = mo != mm, mo == mm
                    fit_v12.rng = np.random.default_rng(0)
                    oof[b] = fit(Xt[a], yt[a]).predict_proba(Xt[b])[:, 1]
                cr = tr
                seeded = True
                cx, cy = capped_map(oof, yt, valid[tr])[1]
            if not seeded:
                log.append(dict(month=int(M), day=d, cutoff=c, n_train=int(tr.sum()), scored=False))
                continue
            assert valid[cr].max() <= c
            pc[te] = np.interp(raw[te], cx, cy)
            # low-rate maps from earlier recursive calibrated predictions only
            # past rows: this month's calibration map applied to the earlier recursive raw predictions (all with
            # valid <= cutoff; as live, maps are fitted on the same predictions the calibration used)
            q = reg_rows[d].copy()
            past_raw = raw[q.k.values]
            is_now = fitm[q.k.values] == M
            q["p"] = np.where(is_now, pc[q.k.values], np.interp(past_raw, cx, cy))
            q.loc[~is_now & (fitm[q.k.values] >= M), "p"] = np.nan
            q["w"] = yw[q.k.values]
            past = q[(q.valid <= c) & np.isfinite(q.p) & (q.p >= 0.05)]
            past = past[regime(d, past).to_numpy()]
            now = q[(fitm[q.k.values] == M) & np.isfinite(q.p) & (q.p >= 0.05)]
            now = now[regime(d, now).to_numpy()]
            assert past.empty or past.valid.max() <= c
            out = now.p.to_numpy().copy()
            maps = {}
            for reg in EAST:
                s = past[past.region == reg]
                a, b = fit_map(s.p.values, s.label.values, s.valid.values)
                maps[reg] = (round(a, 3), round(b, 3), int(s.valid.nunique()))
                mm = (now.region == reg).to_numpy()
                out[mm] = apply_map(out[mm], a, b, True)
            if M % 100 in COOL:
                s = past[(past.region == "WEST") & past.month.isin(COOL)]
                a, b = fit_map(s.p.values, s.w.values, s.valid.values)
                maps["WEST_cool"] = (round(a, 3), round(b, 3), int(s.valid.nunique()))
                mm = (now.region == "WEST").to_numpy()
                out[mm] = apply_map(out[mm], a, b, True)
            fin[te] = pc[te]
            fin[now.k.values] = out
            log.append(dict(month=int(M), day=d, cutoff=c, n_train=int(tr.sum()), train_valid=[int(valid[tr].min()), int(valid[tr].max())],
                            test_init=[int(init[te].min()), int(init[te].max())], cal_rows=int(cr.sum()),
                            cal_months=sorted(int(v) for v in np.unique(imonth[cr])), maps=maps, scored=True))
            print(json.dumps(log[-1]), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"recursive_{base}_{cal}{tag_extra}" + ("_test" if os.environ.get("ERO_REC_TEST") else "")
    np.savez_compressed(OUT / f"{tag}.npz", raw=raw, cal=pc, final=fin, fit_month=fitm)
    (OUT / f"{tag}_log.json").write_text(json.dumps(log, indent=1))
    return log


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="v10")
    ap.add_argument("--cal", default="recursive", choices=["recursive", "window"])
    ap.add_argument("--months", default="")
    ap.add_argument("--check-full", action="store_true")
    a = ap.parse_args()
    run(a.base, a.cal, [int(m) for m in a.months.split(",")] if a.months else None, a.check_full)
