"""Command line:  python -m ero <command> [options]

Pipeline (run in order):
  download-gefs --start 2021-01-01 --end 2025-12-31
  labels  --years 2021 2022 2023 2024 2025
  wpc     --years 2021 2022 2023 2024 2025
  dataset
  train
  verify  [--months 5 6 7 8 9]

Use:
  forecast [--init 2026-10-07]    real-time Day 1-3 outlook from the latest (or given) 00Z GEFS
  case --init 2024-07-09          hindcast maps (out-of-fold) vs WPC and reports
"""
import argparse
import datetime as dt
import sys

import numpy as np
import pandas as pd

from . import config as C


def _date(s):
    return dt.date.fromisoformat(s)


def cmd_forecast(args):
    from . import dataset, features, gefs, grid, model, mrms, plot

    init = dt.datetime.combine(args.init, dt.time(0)) if args.init else gefs.latest_cycle()
    print(f"GEFS {init:%Y-%m-%d %HZ}")
    gefs.download_cycle(init)
    gefs.download_extras(init)
    c = gefs.load_cycle(init)
    mrms.process_antecedent(init.date())
    ante = mrms.load_antecedent(init.date())
    bst, feats = model.load()
    clim = dataset.load_clim()
    for day in C.LEAD_DAYS:
        valid = init.date() + dt.timedelta(days=day - 1)
        F = features.day_features(c, day, valid, clim, ante)
        X = np.column_stack([F[f].ravel() for f in feats])
        prob = plot.smooth_prob(bst.predict(X).reshape(grid.NY, grid.NX))
        stem = C.OUTPUT / f"ero_{init:%Y%m%d}_day{day}"
        np.save(stem.with_suffix(".npy"), prob.astype(np.float32))
        title = f"Day {day}: 12Z {valid:%a %b %d} – 12Z {valid + dt.timedelta(days=1):%a %b %d %Y}   (GEFS {init:%Y%m%d %HZ})"
        print(plot.ero_map(prob, title, stem.with_suffix(".png")))


def cmd_case(args):
    from . import grid, labels, model, plot

    oof = pd.read_parquet(model.OOF_PATH, filters=[("init", "==", int(args.init.strftime("%Y%m%d")))])
    if oof.empty:
        sys.exit("init date not in the out-of-fold table")
    rep = pd.read_parquet(labels.REPORTS_PATH)
    for day in C.LEAD_DAYS:
        g = oof[oof.day == day]
        prob = np.zeros((grid.NY, grid.NX))
        prob[g.iy, g.ix] = g.prob
        wcat = np.zeros((grid.NY, grid.NX))
        wcat[g.iy, g.ix] = g.wpc_cat.clip(lower=0)
        valid = args.init + dt.timedelta(days=day - 1)
        r = rep[rep.valid == pd.Timestamp(valid)]
        title = f"Day {day} valid 12Z {valid:%Y-%m-%d}   (GEFS {args.init:%Y%m%d} 00Z, out-of-fold)"
        print(plot.ero_map(plot.smooth_prob(prob), title,
                           C.OUTPUT / f"case_{args.init:%Y%m%d}_day{day}.png", reports=r, wpc_cat=wcat))


def main():
    ap = argparse.ArgumentParser(prog="python -m ero", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("download-gefs")
    p.add_argument("--start", type=_date, required=True)
    p.add_argument("--end", type=_date, required=True)
    p.add_argument("--months", type=int, nargs="*")
    p.add_argument("--workers", type=int, default=16)
    p = sub.add_parser("download-extras")
    p.add_argument("--start", type=_date, required=True)
    p.add_argument("--end", type=_date, required=True)
    p = sub.add_parser("download-antecedent")
    p.add_argument("--start", type=_date, required=True)
    p.add_argument("--end", type=_date, required=True)
    p = sub.add_parser("download-v3")
    p.add_argument("--source", choices=["operational", "reforecast"], required=True)
    p.add_argument("--start", type=_date, required=True)
    p.add_argument("--end", type=_date, required=True)
    p.add_argument("--every", type=int, default=1)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--ext", action="store_true", help="Days 4-5 extension (forecast hours 90-132)")
    p = sub.add_parser("download-ext")
    p.add_argument("--start", type=_date, required=True)
    p.add_argument("--end", type=_date, required=True)
    p = sub.add_parser("download-ai")
    p.add_argument("--model", choices=["aigefs", "aifsens_ep", "ifsens_ep"], required=True)
    p.add_argument("--start", type=_date, required=True)
    p.add_argument("--end", type=_date, required=True)
    p = sub.add_parser("download-stage4")
    p.add_argument("--start", type=_date, required=True)
    p.add_argument("--end", type=_date, required=True)
    p.add_argument("--workers", type=int, default=4)
    p = sub.add_parser("download-mrms")
    p.add_argument("--start", type=_date, required=True)
    p.add_argument("--end", type=_date, required=True)
    p.add_argument("--workers", type=int, default=12)
    for name in ("labels", "wpc"):
        sub.add_parser(name).add_argument("--years", type=int, nargs="+", required=True)
    p = sub.add_parser("dataset")
    p.add_argument("--start", type=_date)
    p.add_argument("--end", type=_date)
    p.add_argument("--v1", action="store_true", help="original feature set (no extras / antecedent rain)")
    sub.add_parser("train").add_argument("--folds", type=int, default=5)
    p = sub.add_parser("verify")
    p.add_argument("--months", type=int, nargs="*")
    p.add_argument("--truth", choices=["labels", "ufvs"], default="labels")
    sub.add_parser("forecast").add_argument("--init", type=_date)
    sub.add_parser("case").add_argument("--init", type=_date, required=True)
    args = ap.parse_args()

    if args.cmd == "download-gefs":
        from . import gefs
        gefs.download_range(args.start, args.end, months=args.months, workers=args.workers)
    elif args.cmd == "download-extras":
        from . import gefs
        gefs.download_extras_range(args.start, args.end)
    elif args.cmd == "download-antecedent":
        from . import mrms
        mrms.antecedent_range(args.start, args.end)
    elif args.cmd == "download-v3":
        from . import gefs3
        gefs3.download_range(args.start, args.end, args.source, workers=args.workers, every=args.every, ext=args.ext)
    elif args.cmd == "download-ext":
        from . import gefs
        gefs.download_ext_range(args.start, args.end)
    elif args.cmd == "download-ai":
        from . import aiens
        aiens.download_range(args.model, args.start, args.end)
    elif args.cmd == "download-stage4":
        from . import stage4
        stage4.download_range(args.start, args.end, workers=args.workers)
    elif args.cmd == "download-mrms":
        from . import mrms
        mrms.download_range(args.start, args.end, workers=args.workers)
    elif args.cmd == "labels":
        from . import labels
        labels.build_labels(args.years)
    elif args.cmd == "wpc":
        from . import wpc
        wpc.build(args.years)
    elif args.cmd == "dataset":
        from . import dataset
        dataset.build(args.start, args.end, v2=not args.v1)
    elif args.cmd == "train":
        from . import model
        model.train(args.folds)
    elif args.cmd == "verify":
        from . import verify
        verify.run(args.months, args.truth)
    elif args.cmd == "forecast":
        cmd_forecast(args)
    elif args.cmd == "case":
        cmd_case(args)


if __name__ == "__main__":
    main()
