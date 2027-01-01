"""Prospective archive: run today's Day 1-3 ML ERO from the 00Z GEFS and save it with provenance, before the
verifying periods end. Scored later with the same code as the backtests (VALIDATION.md section 6).

    python -m scripts.live_archive [--init YYYY-MM-DD]

Writes output/live/<init>/: day{1,2,3}.npz (probability grids), day{1,2,3}.png, meta.json
(created time, git commit, model file + SHA-256, input cycle, SHA-256 of each grid). Never overwrites an
existing archive entry. Appends one line to output/live/archive_log.txt either way.
"""
import argparse
import datetime as dt
import hashlib
import json
import subprocess
import sys
import traceback

import numpy as np

import lightgbm as lgb

from ero import aiens, config as C, dataset, features, features3, gefs, gefs3, grid, model, mrms, plot, stack, stage4

LIVE = C.OUTPUT / "live"
LIVE.mkdir(parents=True, exist_ok=True)


def sha(path_or_bytes):
    b = path_or_bytes if isinstance(path_or_bytes, bytes) else open(path_or_bytes, "rb").read()
    return hashlib.sha256(b).hexdigest()


def finalize(init, tmp, out, attempt, comp, ai_status, probs):
    """Health verdict and promotion (2026-10-24): COMPLETE / DEGRADED -> tmp promoted to the archive; INVALID -> never
    promoted (moved to output/failed_runs/, error raised), so the last good run stays the newest archive."""
    from scripts import run_health as RH
    warnings = [f"{k}: {v}" for k, v in ai_status.items() if v != "ok"]  # lagged / missing AI feeds
    try:
        mv = json.loads((tmp / "meta_v20.json").read_text())
        warnings += mv.get("input_warnings", [])
        if mv.get("aifs_single", "ok") != "ok":  # early run: 12Z-lagged AIFS Single, or missing
            warnings.append(f"aifs_single: {mv['aifs_single']}")
        if mv.get("warning") and not any(mv["warning"] in w for w in warnings):  # legacy key (2026-11-09 audit)
            warnings.append(mv["warning"])
    except Exception:
        pass
    try:  # the live first guess: low-CAPE rule / Model B inputs that could not be applied (scripts/live_modelb.py)
        warnings += json.loads((tmp / "meta_modelb20.json").read_text()).get("input_warnings", [])
    except Exception:
        pass
    health = {"status": RH.status(comp, warnings, probs), "components": comp, "warnings": warnings,
              "manifest_problems": probs[:30]}
    m = json.loads((tmp / "meta.json").read_text())
    m["health"] = health
    (tmp / "meta.json").write_text(json.dumps(m, indent=1))
    RH.save_latest(init, health)
    print(f"run health: {health['status']} {comp} {warnings}", flush=True)
    if health["status"] == "INVALID":  # never promote: keep the attempt for diagnosis, the last good run stays shown
        failed_dir = C.OUTPUT / "failed_runs" / f"{init:%Y%m%d}-{attempt}"
        failed_dir.parent.mkdir(parents=True, exist_ok=True)
        tmp.rename(failed_dir)
        raise RuntimeError(f"run INVALID (not archived; attempt kept in {failed_dir}): "
                           + "; ".join(f"{k}: {v}" for k, v in comp.items() if k in RH.REQUIRED and v != "ok"))
    tmp.rename(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", type=dt.date.fromisoformat)
    args = ap.parse_args()
    init = dt.datetime.combine(args.init, dt.time(0)) if args.init else gefs.latest_cycle()
    out = LIVE / f"{init:%Y%m%d}"
    if out.exists():
        print(f"{out} already archived; not overwriting")
        return
    from scripts import run_health as RH  # 2026-10-24: approved-release manifest + run health
    probs = RH.check()
    if probs:
        print("MANIFEST PROBLEMS:", *probs[:30], sep="\n  ", flush=True)
        if RH.enforce():
            RH.save_latest(init, {"status": "INVALID", "reason": "model bundle does not match the approved manifest",
                                  "problems": probs[:30], "components": {}, "warnings": []})
            raise RuntimeError(f"manifest: {len(probs)} problem(s), first: {probs[0]}")
    comp = {}

    def done(name, ran=True):
        comp[name] = "ok" if ran else "skipped (switched off)"

    def failed(name, e):
        comp[name] = f"failed: {str(e)[:150]}"
        print(f"{name} failed: {e}", flush=True)
    gefs.download_cycle(init)
    gefs.download_extras(init)
    ante, no_rain = mrms.antecedent(init.date())
    c = gefs.load_cycle(init, ext=False)  # v1.0 was fit without the Days 4-5 merge; keeps reruns identical
    bst, feats = model.load()
    clim = dataset.load_clim()
    # v3 half of the blend: control member + 5-member QPF, Stage IV antecedent rain
    gefs3.download_operational_cycle(init)
    for k in (2, 3, 4):
        stage4.process_day(init.date() - dt.timedelta(days=k))
    with np.load(gefs3.cycle_path(init)) as z:
        c3 = {k: z[k] for k in z.files}
    with np.load(C.MODELS / "pwat_clim3_final.npz") as z:
        clim3 = {"mean": z["mean"], "std": z["std"]}
    v3_model = C.MODELS / "ero_v3_final.txt"
    bst3 = lgb.Booster(model_file=str(v3_model))
    feats3 = json.loads((C.MODELS / "features_v3_final.json").read_text())
    ante3 = features3.antecedent_stage4(init.date())
    e31 = c["mem_apcp"].astype(np.float32)
    # v1.1 (experimental): AI ensembles available before 08Z. Failures never block the v1.0 archive.
    ai_status = {} if no_rain is None else {"mrms_rain": f"missing: {no_rain}"}
    # 2026-10-21: a missing or late run falls back to the previous run, shifted (aiens.*_fallback)
    for name, fn in (("aifsens_ep", lambda: aiens.download_ep_fallback("aifsens_ep", init)),
                     ("aigefs", lambda: aiens.download_aigefs_fallback(init))):
        try:
            _, note = fn()
            if name == "aigefs":  # >= 10 complete members are accepted (ero/aiens.py); fewer than all 31 is a warning
                with np.load(aiens.path("aigefs", init)) as z:
                    nmem = len(z["members"])
                if nmem < len(aiens.AIGEFS_MEMBERS):
                    note = "; ".join(x for x in (note, f"{nmem} of {len(aiens.AIGEFS_MEMBERS)} members") if x)
            ai_status[name] = "ok" if note is None else note
        except Exception as e:
            ai_status[name] = f"FAILED: {e}"[:300]
    try:  # section 66 E2 (Days 4-5): the previous day's 12Z EPS; missing -> Days 4-5 keep v1.2 (live_modelb)
        from scripts.eps12_pull import pull as pull_eps12
        pull_eps12(init)
        ai_status["ifsens_ep12"] = "ok"
    except Exception as e:
        ai_status["ifsens_ep12"] = f"FAILED (Days 4-5 keep v1.2): {e}"[:300]
    stack_model = stack.load() if stack.MODEL_PATH.exists() else None
    for old in LIVE.glob(".*.partial*"):  # leftovers of crashed attempts: moved aside (kept for diagnosis), never reused
        dest = C.OUTPUT / "failed_runs" / old.name.lstrip(".")
        dest.parent.mkdir(parents=True, exist_ok=True)
        old.rename(dest if not dest.exists() else dest.with_name(dest.name + "-dup"))
        print(f"moved leftover attempt {old.name} -> {dest}", flush=True)
    attempt = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    tmp = LIVE / f".{init:%Y%m%d}.partial-{attempt}"  # unique per attempt (2026-10-24): nothing leaks from a failed attempt
    tmp.mkdir()
    now = dt.datetime.now(dt.timezone.utc)
    # late = made after WPC's 08Z issuance of the same day (e.g. laptop asleep at the scheduled time); scored separately
    late = now.replace(tzinfo=None) > init + dt.timedelta(hours=8)
    meta = dict(created_utc=now.isoformat(), late_after_08z=bool(late), init=f"{init:%Y-%m-%d %HZ}",
                git_commit=subprocess.run(["git", "rev-parse", "HEAD"], cwd=C.ROOT, capture_output=True,
                                          text=True).stdout.strip(),
                git_dirty=bool(subprocess.run(["git", "status", "--porcelain"], cwd=C.ROOT, capture_output=True,
                                              text=True).stdout.strip()),
                model_file=str(model.MODEL_PATH.name), model_sha256=sha(model.MODEL_PATH),
                v3_model_file=v3_model.name, v3_model_sha256=sha(v3_model),
                blend="0.5 * v2 + 0.5 * v3 (smoothed after blending)", grids={},
                v11_stack_sha256=stack.sha() if stack_model else None, ai_inputs=ai_status)
    for day in C.LEAD_DAYS:
        valid = init.date() + dt.timedelta(days=day - 1)
        F = features.day_features(c, day, valid, clim, ante)
        X = np.column_stack([F[f].ravel() for f in feats])
        p2 = bst.predict(X).reshape(grid.NY, grid.NX)
        F3 = features3.day_features3(c3, day, valid, clim3, ante3, e31)
        p3 = bst3.predict(np.column_stack([F3[f].ravel() for f in feats3])).reshape(grid.NY, grid.NX)
        prob = plot.smooth_prob(0.5 * p2 + 0.5 * p3).astype(np.float32)
        extra = {}
        if stack_model and str(day) in stack_model["days"]:
            p11, miss = stack.predict_grid(stack_model, init, day, prob)
            extra["prob_v11"] = np.where(grid.land_mask(), p11, 0).astype(np.float32)
            meta.setdefault("v11_missing", {})[f"day{day}"] = miss
        np.savez_compressed(tmp / f"day{day}.npz", prob=prob, p2=p2.astype(np.float32), p3=p3.astype(np.float32),
                            valid=f"{valid:%Y%m%d}", **extra)
        meta["grids"][f"day{day}"] = dict(valid=f"{valid:%Y-%m-%d}", sha256=sha(prob.tobytes()),
                                          max_prob=float(prob[grid.land_mask()].max()))
        title = f"Day {day}: 12Z {valid:%a %b %d} - 12Z {valid + dt.timedelta(days=1):%a %b %d %Y}  (GEFS {init:%Y%m%d} 00Z)"
        plot.ero_map(prob, title, tmp / f"day{day}.png")
        if "prob_v11" in extra:
            plot.ero_map(extra["prob_v11"], title.replace("Day", "v1.1 (experimental) Day", 1), tmp / f"day{day}_v11.png")
    (tmp / "meta.json").write_text(json.dumps(meta, indent=1))
    try:  # Days 4-5 (experimental, Days 1-5 model); a failure here never blocks the Days 1-3 archive
        from scripts.live_d45 import run as run_d45
        run_d45(init, tmp)
        done("Days 4-5")
    except Exception as e:
        failed("Days 4-5", e)
    try:  # v1.2 (experimental), only when switched on: create models/ENABLE_V12 to enable
        from scripts.live_v12 import ENABLE, run as run_v12
        if ENABLE.exists():
            run_v12(init, tmp)
        done("v1.2", ENABLE.exists())
    except Exception as e:
        failed("v1.2", e)
    try:  # v1.4 (experimental, capped calibration), only when switched on: models/ENABLE_V14
        from scripts.apply_v14 import ENABLE as ENABLE14, main as run_v14
        if ENABLE14.exists():
            run_v14(f"{init:%Y%m%d}", out=tmp, live=True)
    except Exception as e:
        print(f"v1.4 failed: {e}")
    try:  # v2.0 shadow (VALIDATION.md section 26), only when switched on: models/ENABLE_V20
        if (C.MODELS / "ENABLE_V20").exists():
            from scripts.live_v20 import run as run_v20
            run_v20(init, tmp)
        done("v2.0", (C.MODELS / "ENABLE_V20").exists())
    except Exception as e:
        failed("v2.0", e)
    try:  # v1.2L shadow (VALIDATION.md section 31), only when switched on: models/ENABLE_V12L
        if (C.MODELS / "ENABLE_V12L").exists():
            from scripts.live_v12l import run as run_v12l
            run_v12l(init, tmp)
    except Exception as e:
        print(f"v1.2L failed: {e}")
    try:  # old first guess (v1.2 base, section 32); retired 2026-10-23 - runs only with models/ENABLE_MODELB_V12
        if (C.MODELS / "ENABLE_MODELB").exists() and (C.MODELS / "ENABLE_MODELB_V12").exists():
            from scripts.live_modelb import run as run_modelb
            run_modelb(init, tmp)
    except Exception as e:
        print(f"Model B failed: {e}")
    try:  # First guess B: same gate on v2.0 (Days 1-3), needs day{N}_v20.npz from the v2.0 shadow above
        if (C.MODELS / "ENABLE_MODELB").exists() and (tmp / "day1_v20.npz").exists():
            from scripts.live_modelb import run as run_modelb
            run_modelb(init, tmp, base="v20")
            done("Model B (v2.0 base)")
            if (tmp / "day1_v20d.npz").exists():  # section 40b shadow (dryness); never affects the first guess above
                try:
                    run_modelb(init, tmp, base="v20d")
                except Exception as e:
                    print(f"dryness shadow first guess failed: {e}")
            for kind in ("ec", "ens"):  # section 48 shadows (ECMWF MUCAPE); never affect the first guess above
                if (tmp / f"day1_v20{kind}.npz").exists():
                    try:
                        run_modelb(init, tmp, base=f"v20{kind}")
                    except Exception as e:
                        print(f"ECMWF {kind} shadow first guess failed: {e}")
            for b in ("v20cpc", "v20cpc1"):  # section 97 shadow (CPC soil moisture); never affects the first guess above
                if any((tmp / f"day{dd}_{b}.npz").exists() for dd in (1, 2, 3)):  # a failed day no longer drops the rest
                    try:
                        run_modelb(init, tmp, base=b)
                    except Exception as e:
                        print(f"CPC shadow first guess ({b}) failed: {e}")
            for b in ("v20s112w25", "v20s112w50"):  # section 113 shadow (two-model target); never affects the first guess
                if any((tmp / f"day{dd}_{b}.npz").exists() for dd in (1, 2, 3)):  # a failed day no longer drops the rest
                    try:
                        run_modelb(init, tmp, base=b)
                    except Exception as e:
                        print(f"section 113 shadow first guess ({b}) failed: {e}")
        if "Model B (v2.0 base)" not in comp:
            comp["Model B (v2.0 base)"] = "failed: no v2.0 grid (v2.0 did not run)" if (C.MODELS / "ENABLE_MODELB").exists()                 else "skipped (switched off)"
    except Exception as e:
        failed("Model B (v2.0 base)", e)
    try:  # impact layer (display only; scripts/impact_layer.py), after the first guess; switch models/ENABLE_IMPACT
        if (C.MODELS / "ENABLE_IMPACT").exists() and (tmp / "day1_v20.npz").exists():
            from scripts.impact_layer import run as run_impact
            run_impact(init, tmp)
            done("impact layer")
    except Exception as e:
        failed("impact layer", e)
    finalize(init, tmp, out, attempt, comp, ai_status, probs)
    print(f"archived {out}")
    try:  # archive every WPC issuance (08Z, 16Z, 20Z, 01Z) for the last two days and today, for later fair comparisons
        from ero.wpc import archive_cycles
        for dd in (init.date() - dt.timedelta(days=2), init.date() - dt.timedelta(days=1), init.date()):
            print(f"WPC cycles {dd}: {archive_cycles(dd)}")
    except Exception as e:
        print(f"WPC cycle archive failed: {e}")
    try:  # extra maps at WPC's internal levels (5/15/25/40/55/70%), outside the archive; never blocks archiving
        from scripts.internal_maps import draw
        draw(f"{init:%Y%m%d}")
    except Exception as e:
        print(f"internal-level maps failed: {e}")
    try:  # local viewer page (output/viewer/classic.html); never blocks archiving
        from scripts.viewer import main as build_viewer
        build_viewer()
    except Exception as e:
        print(f"viewer failed: {e}")


if __name__ == "__main__":
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%MZ")
    try:
        main()
        status = "ok"
    except Exception:
        traceback.print_exc()
        status = "FAILED: " + traceback.format_exc().strip().splitlines()[-1]
    with open(LIVE / "archive_log.txt", "a", encoding="utf-8") as f:
        f.write(f"{stamp} {status}\n")
    sys.exit(0 if status == "ok" else 1)
