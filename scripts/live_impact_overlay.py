"""Live, display only (VALIDATION.md 115c / Phase 2): impact-scale first guess shadow for an init.
Reads output/live/<init>/day{d}_modelb20.npz (the issued first guess, unchanged) and the init's 30-day dryness,
writes output/live/<init>/day{d}_impactov.npz (prob, cat) and meta_impactov.json. Never changes any other file.
    python -m scripts.live_impact_overlay [YYYYMMDD]     (default: today's run; an older one only by its date)
    python -m scripts.live_impact_overlay update 16z|u20 [YYYYMMDD]   impact-scale v3.3 of the Day 1 16Z update / the
        Days 2-3 ~17Z update: the same chain on output/updates/<init>_16z|_u20/day*_modelb20.npz (display only)
"""
import datetime as dt
import hashlib
import json
import sys

import numpy as np

from ero.categories import cat_of, enh_low, enh_mask
from ero import config as C
from scripts.impact_overlay import MODEL, apply_init_detail

LIVE = C.OUTPUT / "live"


UPD = C.OUTPUT / "updates"
UPD_AIFS = {"16z": "v20_inputs_live_2run", "u20": "v20_inputs_live_u20"}   # u20: AIFS replaced by the 06Z run (T1)


def todays(names, what):
    """Today's run (UTC) if it is among `names`, else None: when a run or update failed, the step must leave the last archived one
    as it was issued (until 2026-12-24 it took the newest one there was and redid it with the current rules)."""
    t = f"{dt.datetime.now(dt.timezone.utc):%Y%m%d}"
    if t in names:
        return t
    print(f"impact overlay: no {what} for {t}; nothing written (newest on hand: {max(names, default='none')})")


def recent_rain(init):
    """(30-day rain grid, meta record). Without the newest Stage IV day the grid is "normal" over the whole country: the map is
    made with that, as always, but the run now says so (2026-12-24; the 11/29 run had it)."""
    from ero import grid
    from scripts.build_dryness import dryness_for
    g = dryness_for(dt.datetime.strptime(init, "%Y%m%d"))
    miss = float(np.mean(g["d_missing"][grid.land_mask()]))
    return g["d30"], {"wetness": {"error": f"no recent rain on {miss:.0%} of land, taken as normal"}} if miss > .5 else {}


def update(kind, init=None):
    """Impact-scale v3.3 for an update run directory (Day 1 16Z or Days 2-3 ~17Z); writes day*_impactov.npz there."""
    init = init or todays({p.name[:8] for p in UPD.iterdir() if p.is_dir() and p.name.endswith(f"_{kind}")} if UPD.is_dir() else set(), f"{kind} update")
    if init is None:
        return
    out = UPD / f"{init}_{kind}"
    if not out.is_dir():
        print(f"impact update {kind} {init}: no update directory; nothing written")
        return
    if kind == "u20":
        mu = out / "meta_update.json"
        if not mu.exists() or json.loads(mu.read_text()).get("status") != "ok":
            print(f"impact update u20 {init}: the update was not produced; nothing written")
            return
    d30, wet = recent_rain(init)
    f = C.PROCESSED / UPD_AIFS[kind] / f"{init}.npz"
    aifs, src = {}, None
    if f.exists():
        with np.load(f) as z:
            aifs = {d: z[f"{d}_aifs_tot"] / 25.4 for d in (1, 2, 3) if f"{d}_aifs_tot" in z.files}
        src = f"{UPD_AIFS[kind]}/{init}.npz"
    return write(init, out, d30, aifs, src, extra={"update": kind, **wet}, days=(1,) if kind == "16z" else (2, 3))


def backfill():
    """Impact-scale layer for every archived update run that does not have one yet (viewer step; display only).
    Older runs may lack their AIFS inputs in the cloud state; the QPF floor rule is then skipped (meta aifs_days)."""
    for p in sorted(UPD.iterdir()) if UPD.is_dir() else []:
        kind = p.name[9:]
        if p.is_dir() and kind in UPD_AIFS and not any(p.glob("day*_impactov.npz")) and any(p.glob("day*_modelb20.npz")):
            try:
                update(kind, p.name[:8])
            except Exception as e:
                print(f"impact update backfill {p.name}: {str(e)[:150]}")


WEST_AREA_START = "20261224"   # first 00Z run with the section 251 step; a redo of an older archived run stays without it
STEPS = {"wetness": "recent-rain step", "nudger": "summer step", "regime_r": "drier-setup step", "h1": "intensity step", "op166": "upper-end step", "east_cool": "East step", "east_long": "East long-record step",
         "west_cool": "Pacific Northwest step", "west_area": "West Coast step", "refs_step": "REFS step", "dry_day": "dry-day step", "final_checks": "last checks"}


def step_errors(meta):
    """Steps that failed and were skipped in one meta_impactov.json (the map is written without them): ["West Coast step: why", ...]"""
    out = []
    for k, name in STEPS.items():
        m = meta.get(k)
        if isinstance(m, dict):
            out += [f"{name}: {m[e]}" for e in ("error", "gate_error") if m.get(e)]
    return out


def report(errs):
    """The map is already written; a skipped step must still show up in the workflow's failed steps."""
    if errs:
        raise SystemExit("impact overlay: map written WITHOUT " + "; ".join(errs))


def main():
    if sys.argv[1:2] == ["backfill"]:
        return backfill()
    if sys.argv[1:2] == ["update"]:
        return report(update(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None))
    init = sys.argv[1] if len(sys.argv) > 1 else todays({p.name for p in LIVE.iterdir() if p.is_dir() and p.name.isdigit()}, "run")
    if init is None:
        return
    out = LIVE / init
    d30, wet = recent_rain(init)
    aifs, src = {}, None
    for sub in ("v20_inputs_live_2run", "v20_inputs_live"):
        f = C.PROCESSED / sub / f"{init}.npz"
        if f.exists():
            with np.load(f) as z:
                aifs = {d: z[f"{d}_aifs_tot"] / 25.4 for d in (1, 2, 3) if f"{d}_aifs_tot" in z.files}
            src = f"{sub}/{init}.npz"
            break
    report(write(init, out, d30, aifs, src, extra=wet))


def east_step(init, sh, pre, valid):
    """Last step of the chain (scripts/east_cool.py): (final grids, grids before it, hatch masks, meta record)."""
    sh, pre_ec, hatch, ec = dict(sh), {}, {}, {}
    try:   # sections 185 / 187: East cool-season MDT limits on Days 3-5; any failure -> unchanged
        from scripts import east_cool as east
        mdl = json.loads(MODEL.read_text())
        for d in sorted(sh):
            r_ = east.apply(sh[d], pre[d], d, valid[d], mdl)
            if r_ is not None:
                n0 = int((np.nan_to_num(sh[d]) >= 0.40).sum())
                pre_ec[d], (sh[d], hatch[d]) = sh[d], r_
                ec[str(d)] = {"mdt_before": n0, "mdt_after": int((np.nan_to_num(sh[d]) >= 0.40).sum()), "hatched": int(hatch[d].sum())}
    except Exception as e:
        sh.update(pre_ec)
        return sh, {}, {}, {"error": str(e)[:150]}
    try:   # section 189: a remaining East cool-season MDT needs instability or wet ground; any failure -> the 187 result
        todo = [d for d in pre_ec if (np.nan_to_num(pre_ec[d]) >= 0.40).any()] if east.GATE else []
        if todo:
            with np.load(east.SOIL_Q80) as zq:
                q80 = zq["q80"]
            inp = east.gate_inputs(init, todo)
            for d in todo:
                if d not in inp:
                    ec[str(d)]["gate"] = "inputs missing; unchanged"
                    continue
                g_, cut, back = east.gate(sh[d], *inp[d], q80, valid[d], mdl, before=pre_ec[d] if d == 3 else None)
                sh[d], hatch[d] = g_, (hatch[d] | cut) & ~back
                ec[str(d)].update(gate=int(cut.sum()), given_back=int(back.sum()), mdt_after=int((np.nan_to_num(g_) >= 0.40).sum()),
                                  hatched=int(hatch[d].sum()))
    except Exception as e:
        ec["gate_error"] = str(e)[:150]
    return sh, pre_ec, hatch, ec


def long_step(init, sh, pre_ec, hatch, valid):
    """Section 281: Day 3 Moderates in the East outside the Northeast placed with a long record (scripts/east_long.py), in place of 187 / 189 there:
    (final grids, hatch masks, Day 3 as 187 / 189 left it, meta record). Any failure -> the 187 / 189 map."""
    try:
        from scripts import east_long
        if 3 not in pre_ec or not east_long.applies(init, 3, valid[3]):
            return sh, hatch, {}, {}
        g, h, rec = east_long.step(init, 3, valid[3], sh[3], pre_ec[3], hatch[3])
        return {**sh, 3: g}, {**hatch, 3: h}, {3: sh[3]}, rec
    except Exception as e:
        return sh, hatch, {}, {"error": str(e)[:150]}


def write(init, out, d30, aifs, src, extra=None, days=range(1, 6)):
    """Shadow for one archived run directory from its issued first guess; shared by the live step and the hindcast."""
    d0 = dt.datetime.strptime(init, "%Y%m%d")
    probs, valid, sevs = {}, {}, {}
    for d in days:
        f = out / f"day{d}_modelb20.npz"
        if f.exists():
            with np.load(f) as zb:
                probs[d] = zb["prob"].astype(np.float32)
                if "severity" in zb.files and "tau" in zb.files and zb["tau"].size and zb["tau"].dtype != object:
                    t = float(zb["tau"]) if np.ndim(zb["tau"]) == 0 else None
                    if t is not None and np.isfinite(t):
                        sevs[d] = (zb["severity"].astype(np.float32), t)
            valid[d] = int((d0 + dt.timedelta(days=d - 1)).strftime("%Y%m%d"))
    if not probs:
        print(f"impact overlay {init}: no day*_modelb20.npz; nothing written")
        return
    nud, nst = {}, {}
    try:   # section 155: impact nudger on enabled (Jun-Sep) valid days only; any failure -> Candidate C
        from scripts.impact_nudger import live_cal
        nud, nst = live_cal(init, probs, valid, d30, out)
    except Exception as e:
        nst = {"error": str(e)[:100]}
    regimes, rst, inten = {}, {}, {}
    try:   # section 176: regime R (CAPE < 250 J/kg, peak 6-h AI rain < .5 x FFG6) from the run's 00Z inputs; any failure -> live line
        from scripts.support72 import regime_of
        fi, fv = C.PROCESSED / "ingr_inputs" / f"{init}.npz", C.PROCESSED / "v20_inputs_live_2run" / f"{init}.npz"
        if fi.exists() and fv.exists():
            with np.load(fi) as zi, np.load(fv) as zv:
                for d in probs:
                    ks = [f"{d}_cape_max", f"{d}_r_aifs_pk6", f"{d}_r_ag_pk6"]
                    if d <= 3 and ks[0] in zi.files and ks[1] in zv.files and ks[2] in zv.files:
                        ratio = np.fmax(zv[ks[1]].astype(float), zv[ks[2]].astype(float))
                        regimes[d] = regime_of(zi[ks[0]].astype(float), ratio) == "R"
                        inten[d] = (ratio, zi[ks[0]].astype(float))   # 178: intensity calibration inputs
        rst = {"days": sorted(regimes), "cells": {str(d): int(g.sum()) for d, g in regimes.items()}}
    except Exception as e:
        regimes, rst, inten = {}, {"error": str(e)[:100]}, {}
    cf = {}
    try:
        det = apply_init_detail(int(init), probs, valid, d30, aifs, sevs, cal_override=nud, regimes=regimes, inten=inten, cf=cf)
        h1 = {"days": sorted(cf), "inputs_days": sorted(inten)}
    except Exception as e:   # 178 fallback: any failure in the intensity calibration -> the plain calibration
        cf, h1 = {}, {"error": str(e)[:150], "fallback": "plain calibration"}
        det = apply_init_detail(int(init), probs, valid, d30, aifs, sevs, cal_override=nud, regimes=regimes)
    sh = {d: g for d, (g, _) in det.items()}
    pre166, op = {}, {}
    try:   # section 166 / 173: MDT / HIGH operating point on Days 1-3 (models/op166.json); any failure -> unchanged
        from scripts.op166 import MODEL as OPM, apply as op166
        if OPM.exists() and not (C.MODELS / "OP166_OFF").exists():
            opm = json.loads(OPM.read_text())
            for d in sorted(sh):
                if d <= 3:
                    pre166[d] = sh[d]
                    sh[d], op[str(d)] = op166(sh[d], d, valid[d], opm)
        else:
            op = {"applied": False, "reason": "models/op166.json missing or models/OP166_OFF present"}
    except Exception as e:
        sh.update(pre166)
        op = {"error": str(e)[:150]}
    sh, pre_ec, hatch, ec = east_step(init, sh, {d: det[d][1] for d in sh}, valid)
    sh, hatch, pre_el, el = long_step(init, sh, pre_ec, hatch, valid)
    pre_wc, wc = {}, {}
    try:   # sections 191a / 194: West cool-season Days 4-5 (scripts/west_cool.py); any failure -> unchanged
        from scripts import west_cool as west
        sh, pre_wc, wc = west.step(init, sh, {d: det[d][1] for d in sh}, probs, valid, json.loads(MODEL.read_text()))
    except Exception as e:
        wc = {"error": str(e)[:150]}
    pre_wa, wa = {}, {}
    try:   # section 251: West Coast Moderates by area and the Los Angeles High, Days 1-3 (scripts/west_area.py); any failure -> unchanged
        from scripts import west_area
        if init < WEST_AREA_START:
            wa = {"applied": False, "reason": "before the start date"}
        else:
            sh, pre_wa, wa = west_area.step(init, sh, {d: det[d][1] for d in sh}, probs, valid, json.loads(MODEL.read_text()), aifs)
    except Exception as e:
        wa = {"error": str(e)[:150]}
    pre_rf, rf = {}, {}
    try:   # sections 227-237: REFS / RRFS step on Marginal and Slight, Days 1-3 (scripts/live_refs.py); any failure -> unchanged
        from scripts import live_refs
        sh, pre_rf, rf = live_refs.step(init, sh, valid, (extra or {}).get("update"), out)
        for d in hatch:   # 301b: a box REFS made Moderate again is no longer hatched as "taken out"
            hatch[d] = hatch[d] & (np.nan_to_num(sh[d]) < 0.40)
    except Exception as e:
        rf = {"error": str(e)[:150]}
    pre_dd, dd = {}, {}
    try:   # section 295: no Day 1 Marginal / Slight in the East (Oct-Apr) where no model has rain (scripts/dry_day.py); any failure -> unchanged
        from scripts import dry_day
        sh, pre_dd, wet, dd = dry_day.step(init, sh, valid, (extra or {}).get("update"), out)
        if wet is not None and 1 in pre_rf:   # the map without the REFS step gets the same rule, so the two differ by REFS alone
            pre_rf[1] = dry_day.clear(pre_rf[1], wet)[0]
    except Exception as e:
        dd = {"error": str(e)[:150]}
    pre_fc, fc = {}, {}
    try:   # section 311: no High in the Northeast October-May, held boxes stay Slight, Days 1-3 (scripts/final_checks.py); any failure -> unchanged
        from scripts import final_checks
        raw = {d: probs[d] for d in sh}
        sh, pre_fc, fc = final_checks.step(init, sh, raw, valid)
        if pre_rf:   # the map without the REFS step gets the same rule, so the two differ by REFS alone
            pre_rf = final_checks.step(init, pre_rf, raw, valid)[0]
    except Exception as e:
        fc = {"error": str(e)[:150]}
    meta = {"init": init, "model_sha256": hashlib.sha256(MODEL.read_bytes()).hexdigest(), "days": {},
            "written": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
            "note": "display-only shadow (VALIDATION 115c/115e/115g, Phase 2); the issued first guess is unchanged",
            "aifs_source": src, "aifs_days": sorted(aifs), "sev_override_days": sorted(sevs), "nudger": nst, "op166": op, "east_cool": ec, **({"east_long": el} if el else {}), **({"west_cool": wc} if wc else {}), **({"west_area": wa} if wa else {}), "refs_step": rf, **({"dry_day": dd} if dd else {}), "final_checks": fc, "regime_r": rst, "h1": h1, **(extra or {})}
    for d, g in sh.items():
        cat = cat_of(np.nan_to_num(g, nan=0.0)).astype(np.uint8)
        extra_ = {"pre166": pre166[d].astype(np.float32)} if d in pre166 else {}   # before the 166 operating point
        if d in cf:   # 178: the same chain on the plain calibration (counterfactual for verification)
            extra_["prob_c0"] = cf[d].astype(np.float32)
        if d in hatch:   # values before the East cool-season step, and the cells it took out of MDT
            extra_["pre_ec"], extra_["hatch"] = pre_ec[d].astype(np.float32), hatch[d]
        if d in pre_el:   # Day 3 as the 187 / 189 rules alone leave it, kept to compare the two on new storms (281)
            extra_["pre_el"] = pre_el[d].astype(np.float32)
        if d in pre_wc:   # values before the West cool-season step
            extra_["pre_wc"] = pre_wc[d].astype(np.float32)
        if d in pre_wa:   # values before the West Coast step by area
            extra_["pre_wa"] = pre_wa[d].astype(np.float32)
        if d in pre_rf:   # values before the REFS / RRFS step (the map as it was made until 2026-12-23)
            extra_["pre_refs"] = pre_rf[d].astype(np.float32)
        if d in pre_dd:   # values before the dry-day step
            extra_["pre_dry"] = pre_dd[d].astype(np.float32)
        if d in pre_fc:   # values before the last checks
            extra_["pre_final"] = pre_fc[d].astype(np.float32)
        np.savez_compressed(out / f"day{d}_impactov.npz", prob=g.astype(np.float32), cat=cat,
                            pre=det[d][1].astype(np.float32), **extra_)  # pre = before area rules (display only)
        meta["days"][str(d)] = {"max": float(np.nanmax(g)) if np.isfinite(g).any() else None,
                                "cells": [int((cat == k).sum()) for k in (1, 2, 3, 4)]}
        em = enh_mask(g)
        if em is not None:   # Enhanced band (ero/categories.py); absent while Enhanced is off
            meta["days"][str(d)]["enh_cells"] = int(em.sum())
            meta["enh_low"] = enh_low()
    (out / "meta_impactov.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"impact overlay {init}: " + "; ".join(f"day{d} max {v['max']:.2f} MRGL/SLGT/MDT/HIGH {v['cells']}" for d, v in meta["days"].items()))
    print(f"East long-record step {init}: " + (json.dumps(el) if el else "off or out of season"))
    print(f"West area step {init}: " + (json.dumps(wa) if wa else "off or out of season"))
    print(f"REFS step {init}: " + ("; ".join(f"day{d} {v.get('source') or v.get('reason')} {v.get('cells_before', '')} -> {v.get('cells_after', '')}" if isinstance(v, dict) else f"{d}: {v}" for d, v in rf.items()) or "nothing"))
    print(f"Dry-day step {init}: " + (json.dumps(dd) if dd else "no Day 1 in this run"))
    print(f"Last checks {init}: " + json.dumps(fc))
    return step_errors(meta)


if __name__ == "__main__":
    main()
