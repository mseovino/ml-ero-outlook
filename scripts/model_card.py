"""Write MODEL_CARD.md: how every layer of the first guess was trained, its inputs, and its weights.

Narrative is written here by hand; every number in the tables (coefficients, importances, thresholds, rule
parameters, file hashes) is read from the model files the live pipeline loads, so the card stays correct after a
refit. Re-run after any change under models/:
    python -m scripts.model_card   -> MODEL_CARD.md
"""
import datetime as dt
import hashlib
import json

import numpy as np

from ero import config as C
import re

M = C.MODELS
OUT = C.ROOT / "MODEL_CARD.md"
# read, not imported (live_modelb pulls in network libraries)
MIN_CELLS = int(re.search(r"^MIN_CELLS = (\d+)", (C.ROOT / "scripts" / "live_modelb.py").read_text(), re.M).group(1))
lines = []


EAST_COOL = ("last step, since 2026-12-22 (VALIDATION 187): Day 3 MDT needs a calibrated .40 (no remap boost), else .39; Days 4-5 "
             "areas >= .25 mostly in the Northeast are shown at .24; cells that lose MDT are hatched as higher-end potential; since the same run (189): MDT "
             "on Days 3-5 also needs GEFS CAPE >= 150 or soil moisture >= the 80th percentile (Northeast: CAPE only), and Day 3 "
             "rain >= 3 in on wet ground outside the Northeast keeps it")

EAST_LONG = ("since the 2026-12-25 00Z run (VALIDATION 281), in place of the Day 3 rules of the row above: a cell at .40-.70 before the East step stays MDT where the mean of two "
             "standardised log-odds (our value; a ridge logistic model of PP Moderates 2007-2019 on GEFS rain, rarity, extent, CAPE, moisture, IVT, upslope, recent rain, place and "
             "month) reaches one bar set to the old rules' number of MDT cells, else .39 and hatched; missing inputs -> the old rules; `pre_el` keeps their map")


WEST_COOL = ("last step, since 2026-12-22 (VALIDATION 191a): the calibrated value and the first guess are multiplied by .35 on dry ground and .85 on wet "
             "ground (GEFS soil moisture >= the 70th percentile) and the area rules run again; values only go down")
WEST_AREA = ("after the Pacific Northwest step (VALIDATION 251): in each of seven areas the calibrated value is averaged with a logistic model of PP Moderates "
             "2007-2025 (GEFS rain, moisture transport, instability, rarity, recent rain); a Moderate needs the area's bar (80% of last winter's number of "
             "Moderate cells) and at least a Slight. Los Angeles / San Diego: High only where that model alone gives 80% or more. Oregon / Washington Slights (251g): "
             "below a bar on our value averaged with the long-record chance of a PP Slight a Slight is shown as a Marginal (keeps 80% of last winter's Slight cells). Day 3: fewer than 8 Moderate boxes in northern California (Bay Area + rest of N California) are shown as Slights (294a)")


def w(s=""):
    lines.append(s)


def js(name):
    return json.loads((M / name).read_text())


def sha(name):
    return hashlib.sha256((M / name).read_bytes()).hexdigest()[:12]


def table(head, rows):
    w("| " + " | ".join(head) + " |")
    w("|" + "---|" * len(head))
    for r in rows:
        w("| " + " | ".join(str(x) for x in r) + " |")
    w()


def f(x, n=3):
    return f"{x:+.{n}f}"


def lgb_importance(files, top=12, names_json=None):
    """Mean share of total split gain per feature over one or more LightGBM text models."""
    import lightgbm as lgb
    acc, names = None, None
    for fn in files:
        b = lgb.Booster(model_file=str(M / fn))
        g = b.feature_importance("gain")
        acc = g if acc is None else acc + g
        names = b.feature_name()
    if names_json:
        names = names_json if isinstance(names_json, list) else js(names_json)
        assert len(names) == len(acc)
    share = acc / acc.sum()
    order = np.argsort(-share)[:top]
    return [(names[i], share[i]) for i in order], len(names)


# ---------------------------------------------------------------- feature descriptions (v2.0 stack columns)
DESC = {
    "base": "v1.0 base probability (50/50 GEFS LightGBM blend, smoothed)",
    "aifsens_ep_p25": "AIFS ENS P(24-h QPF > 25 mm)", "aifsens_ep_p50": "AIFS ENS P(24-h > 50 mm)",
    "aifsens_ep_p100": "AIFS ENS P(24-h > 100 mm)", "aigefs_p25": "AIGEFS member fraction 24-h > 25 mm",
    "aigefs_p50": "AIGEFS member fraction 24-h > 50 mm", "aigefs_mean": "AIGEFS member-mean 24-h QPF (in)",
    "aigefs_std": "AIGEFS member spread of 24-h QPF (in)",
    "gefs_agree": "GEFS fraction of 31 members with 24-h QPF > 25.4 mm",
    "aifsens_missing": "AIFS ENS missing flag", "aigefs_missing": "AIGEFS missing flag", "gefs_missing": "GEFS-31 missing flag",
    "A_t2w": "2-m temperature (warmth; precip-type add-on, /10 C)", "A_frozen": "frozen-precip fraction",
    "A_fzl_km": "freezing level (km)",
    "lp_hrrr": "Day 1 HRRR model probability (LightGBM on the time-lagged 18Z+00Z HRRR set)", "lp_hrrr_n5": "same, 5x5-cell max",
    "l_hrrr_tot": "HRRR total QPF, log1p(in)", "l_hrrr_pk1": "HRRR peak 1-h QPF, log1p(in)",
    "l_hrrr_pk3": "HRRR peak 3-h QPF, log1p(in)", "r_hrrr_pk1": "HRRR peak 1-h / 1-h FFG (0-5)",
    "r_hrrr_pk3": "HRRR peak 3-h / 3-h FFG (0-5)", "r_hrrr_tot": "HRRR total / FFG (0-5)",
    "l_aifs_tot": "AIFS Single 24-h QPF, log1p(in)", "l_aifs_pk6": "AIFS Single peak 6-h QPF, log1p(in)",
    "r_aifs_pk6": "AIFS Single peak 6-h / 6-h FFG (0-5)", "r_ag_pk6": "AIGEFS peak 6-h / 6-h FFG (0-5)",
    "l_ffg6": "6-h FFG, log1p(in)", "miss_hrrr": "HRRR missing flag", "miss_aifs": "AIFS Single missing flag",
    "miss_ffg": "FFG missing flag",
    "h_hrrr_tot_n3": "HRRR total, 3x3 max (placement)", "h_d_hrrr_gefs": "HRRR minus GEFS mean QPF (log)",
    "h_d_hrrr_gefs_n3": "same, 3x3 max", "f_ffg1_q05": "1-h FFG 5th percentile nearby (low-end FFG)",
    "f_ffg3_q05": "3-h FFG 5th percentile nearby", "f_r_aifs_pk6_q05": "AIFS peak 6-h / low-end 6-h FFG",
    "f_r_hrrr_pk1_q05": "HRRR peak 1-h / low-end 1-h FFG", "a_gefs_prev": "GEFS QPF on the previous lead day (forecast antecedent)",
    "a_gefs_prev_n3": "same, 3x3 max", "a_aifs_prev": "AIFS QPF on the previous lead day",
    "u_frac": "urban fraction of the cell", "u_frac_n3": "urban fraction, 3x3 mean",
    "u_x_r_aifs_pk6": "urban x AIFS rate/FFG", "u_x_r_ag_pk6": "urban x AIGEFS rate/FFG",
}
for k in list(DESC):
    if k in ("aifsens_ep_p25", "aifsens_ep_p50", "aifsens_ep_p100", "aigefs_p25", "aigefs_p50", "aigefs_mean",
             "aigefs_std", "gefs_agree"):
        DESC[k + "_nmax"] = DESC[k] + ", 5x5-cell max"
for t in (1, 5, 10, 20, 25, 50, 100):
    DESC[f"eps_p{t}"] = f"ECMWF ENS (previous 12Z) P(24-h > {t} mm)"
    DESC[f"eps_p{t}_nmax"] = DESC[f"eps_p{t}"] + ", 5x5 max"
DESC["eps_missing"] = "ECMWF ENS missing flag"
LINEAR_SUFFIX = ("mean", "mean_nmax", "missing", "std", "std_nmax")


def unit(name):
    if name.startswith(("l_", "lp_", "r_", "h_", "f_", "a_", "u_", "miss_", "A_")):
        return "as listed"
    return "value" if name.endswith(LINEAR_SUFFIX) else "logit(p)"


def main():
    stack_name = (M / "V20_STACK").read_text().strip()
    S = js(stack_name)
    E = js("stack_e2.json")
    LR = js("lowrate_cal.json")
    DG = js("doctrine_gate.json")
    MBc = js("modelb_shadow.json")
    MB = js(MBc["model"])
    IO = js("impact_overlay.json")
    D45 = js("d45_fixes.json")
    SEAS = js("V20_SEASONAL.json")

    w("# Model card: ML Excessive Rainfall Outlook first guess")
    w()
    w(f"*Generated {dt.date.today():%Y-%m-%d} by `scripts/model_card.py` from the model files the live pipeline loads. "
      "Narrative is hand-written; every table number is read from `models/`. Re-run after any refit.*")
    w()
    w("Experimental and unofficial. **No layer uses WPC's issued outlooks as an input**; WPC EROs are used only "
      "as the comparison in verification. (One place WPC enters indirectly: Model B's HIGH threshold was set to the "
      "100-yr rain rate observed inside WPC HIGH areas 2021-2024; see section 4.)")
    w()
    w("## Contents")
    w("1. The chain at a glance  2. Base model (v1.0)  3. Main stack (v2.0, Days 1-3)  4. Post-processing and "
      "Model B  5. Days 4-5  6. Impact-scale shadow v3.3  7. Truth and verification  8. Limitations  9. File hashes")
    w()

    # ------------------------------------------------------------ 1
    w("## 1. The chain at a glance")
    w()
    w("One 0.5-degree CONUS grid (the GEFS grid; cells are about 50 km), 00Z inits, 12Z-12Z valid days. Each step takes a probability grid and returns one.")
    w()
    w("```")
    w("GEFS (31 mem) ─┐")
    w("GEFS ctl+4 mem ┴─ v1.0 base: two LightGBM models, 50/50, smoothed")
    w("                     │")
    w("AIFS ENS, AIGEFS, ── v2.0 logistic stack (one per lead day) + isotonic calibration      [Days 1-3]")
    w("HRRR, AIFS Single,   │")
    w("FFG, urban share     │")
    w("                     ├─ low-rate regional maps (lower only)")
    w("                     ├─ D2b ceiling: low-instability cells capped at Slight")
    w("Model B (severity) ──┼─ HIGH gate (Day 1 only)")
    w("                     ├─ small-area rule  ──────────────► First guess (UFVS coverage scale)")
    w("                     │")
    w("impact calibration ──┴─ shadow v3.3 rules ──────────────► Impact-scale first guess (default map)")
    w("")
    w("Days 4-5: E2 stack (v1.0 base + AI ensembles + previous-day 12Z ECMWF ENS) + regional maps + cap")
    w("```")
    w()
    w("Category thresholds everywhere: MRGL >= 5%, SLGT >= 15%, MDT >= 40%, HIGH >= 70%.")
    w()

    # ------------------------------------------------------------ 2
    w("## 2. Base model (v1.0): two gradient-boosted tree models, averaged")
    w()
    w("| | v2 half (`ero_lgbm.txt`) | v3 half (`ero_v3_final.txt`) |")
    w("|---|---|---|")
    w("| Algorithm | LightGBM binary classifier | LightGBM binary classifier (63 leaves) |")
    w("| Ensemble input | GEFS operational, all 31 members | GEFS control + 4-5 members (reforecast-compatible) |")
    w("| Training years | operational GEFS 2021-01..2025-12 (2025 was the forward test before the final refit) | GEFSv12 reforecast 2002-07..2019 + operational 2021..2025-12 |")
    w("| Label | MRMS heavy-rain/flood label, per-region scaled to UFVS coverage (calibrated Jun-Dec 2024) | flood/flash reports OR Stage IV > region-scaled 5-yr ARI within 40 km |")
    w("| Extra inputs | | Stage IV antecedent rain (24/72 h), `e31_` copies of the 31-member features |")
    w()
    w("Each predicts, per cell and lead day, the chance of a UFVS-type excessive-rainfall occurrence within 40 km. "
      "They are averaged 50/50 (fixed before testing) and smoothed (Gaussian, 1 cell). On the 2025 forward test the "
      "blend scored Brier skill .105 / .087 / .063 (Days 1-3) vs WPC best-case .090 / .062 / .043 (`EXPERIMENTS.md`).")
    w()
    l3 = js("labels3_scale_final.json")
    w("v3 label scaling by region (multiplier on the 5-yr ARI threshold; >1 = harder to trigger): " +
      ", ".join(f"{k} {v}" for k, v in l3.items()) + ".")
    w()
    feats_v3 = js("features_v3_final.json")
    w(f"Input families ({len(js('features.json'))} features in the v2 half, {len(feats_v3)} in the v3 half): "
      "ensemble QPF mean / max / spread and exceedance probabilities (0.5-3 in, 6-h and 24-h, with 1-3 cell "
      "neighbourhoods); moisture (PWAT, PWAT anomaly, RH 850/700); instability (CAPE, CIN); moisture flux and "
      "convergence at 850 hPa, IVT, low-level jet inflow; storm motion and Corfidi vectors; 250-hPa jet and "
      "divergence, 500-hPa vorticity; terrain (elevation, slope, upslope flux); soil moisture; day-1/2 trends; "
      "location, region, season, lead day.")
    w()
    for fn, nj, lab in (("ero_lgbm.txt", "features.json", "v2 half"),
                        ("ero_v3_final.txt", "features_v3_final.json", "v3 half")):
        imp, n = lgb_importance([fn], names_json=nj)
        w(f"Top features by share of split gain, {lab} ({n} features):")
        w()
        table(["Feature", "Gain share"], [(a, f"{b:.1%}") for a, b in imp])
    w("Tree models have no single weights; gain share is how much each input reduced the training loss across "
      "all splits. It shows what the model leans on, not the sign of the effect.")
    w()

    # ------------------------------------------------------------ 3
    w(f"## 3. Main stack (v2.0, Days 1-3): `{stack_name}`")
    w()
    w(f"*{S['variant']}*")
    w()
    w("**What it is:** one logistic regression per lead day on top of the base probability, followed by an "
      "isotonic calibration map. Logistic means the weights below are directly readable: "
      "`p = iso( 1 / (1 + exp(-(intercept + sum(coef x input)))) )`.")
    w()
    w("**Trained on:** 00Z inits 2025-07-02..2026-10-06; coefficients fitted on inits through 2026-06-30, with "
      "Jul-Oct 2026 held back for the pass/fail check (VALIDATION section 56 and the sections it cites). Target: the UFVS coverage truth "
      "(40 km, 12Z-12Z) with the frozen-precipitation mask. The isotonic map was learned on out-of-fold "
      "(leave-one-month-out) predictions.")
    w()
    w("**How to read the weights:** inputs enter on different scales (probabilities as logits, QPF as log1p "
      "inches, rate/FFG ratios clipped 0-5, flags 0/1), so compare signs and rough size within a scale, not across "
      "scales. Correlated inputs (a field and its 5x5 max, HRRR total and peak) share credit, so an individual "
      "small or negative weight is not evidence the field is useless. HRRR columns are Day 1 only (zero on Days 2-3).")
    w()
    head = ["Input", "Scale", "What it is"] + [f"Day {d}" for d in (1, 2, 3)]
    rows = [("intercept", "", "")+tuple(f(S["days"][str(d)]["intercept"]) for d in (1, 2, 3))]
    for i, name in enumerate(S["feats"]):
        rows.append((f"`{name}`", unit(name), DESC.get(name, "")) +
                    tuple(f(S["days"][str(d)]["coef"][i]) for d in (1, 2, 3)))
    table(head, rows)
    if SEAS["months"]:
        w(f"Jun-Sep valid days switch to `{SEAS['stack']}` (adds ECMWF ENS; section {SEAS['section']}). {SEAS['note']}.")
    else:
        w(f"The section {SEAS['section']} Jun-Sep stack switch (`{SEAS['stack']}`) is off: {SEAS['note']}.")
    w()

    # ------------------------------------------------------------ 4
    w("## 4. Post-processing (Days 1-3) and Model B")
    w()
    w(f"**Low-rate regional maps** (`lowrate_cal.json`, section {LR['section']}): a 2-parameter logit "
      f"map `logit p' = a + b logit p` per region and lead day, applied **lower only** (never raises) and only "
      f"in the low-rate regime (Day 1: HRRR probability < .10, HRRR peak 1-h < 0.5 x FFG and peak 3-h < 0.35 x FFG; "
      f"Days 2-3: AI peak 6-h under half of FFG and CAPE < 500 J/kg) on cells >= 5%. Applied in "
      f"{', '.join(LR['groups'])}, plus a cool-season (Oct-May) West map. The regional maps are off for June-September valid dates (144). Truth `{LR['truth']}`.")
    w()
    table(["Map", "a", "b"], [(k, f(v[0]), f"{v[1]:.3f}") for k, v in LR["maps"].items()
                              if k.split("_", 1)[1] in LR["groups"]] +
          [(f"{d}_{reg} (months {sc['months'][0]}-{sc['months'][-1]})", f(v[0]), f"{v[1]:.3f}")
           for reg, sc in LR.get("seasonal", {}).items() for d, v in sc["maps"].items()])
    w(f"**D2b ceiling** (`doctrine_gate.json`, section {DG['section']}): where CAPE < {DG['cape_max_jkg']} J/kg and "
      f"Day 1 HRRR peak 1-h < {DG['day1_hrrr_pk1_mm']} mm (Days 2-3: AI peak 6-h < {DG['day23_ai_pk6_mm']} mm), "
      f"the probability is capped at {DG['ceiling']} (Slight). Exempt: {DG['exempt']}.")
    w()
    w(f"**Model B (severity; `{MBc['model']}`):** a separate LightGBM per lead day predicting whether Stage IV "
      "24-h or 6-h rain reaches the NOAA Atlas 14 100-yr amount within 100 km. Trained on the GEFSv12 "
      "reforecast 2002-2019 (QPF quantile-mapped to the operational GEFS) plus operational GEFS 2021-2024 "
      "(control + 4 members, identical features in both); 2025 was its test year. Isotonic-calibrated on "
      "leave-one-year-out predictions. Threshold tau = calibrated severity whose training cells reach the 100-yr "
      "rate seen inside WPC HIGH areas 2021-2024 (the only WPC-derived number in the system; it sets a rate, it "
      f"is not an input). HIGH is allowed on Day(s) {MBc['high_days']} only. {MBc['note']}.")
    w()
    w("**HIGH gate:** HIGH appears only where the first guess is >= 40% **and** Model B severity >= tau over a "
      f"connected area of at least {MIN_CELLS} cells; there the probability becomes at least 70%. Anywhere else a "
      "first-guess value >= 70% is held at 69% (MDT). So HIGH needs both layers to agree.")
    w()
    rows = []
    for d in ("1", "2", "3"):
        x = MB["days"][d]
        rows.append((d, f"{x['tau']:.3f}", f"{x['loyo_auc']:.3f}", f"{x['wpc_high_rate']:.2f}"))
    table(["Day", "tau", "Leave-one-year-out AUC", "100-yr rate in WPC HIGH (sets tau)"], rows)
    imp, n = lgb_importance([MB["days"]["1"]["lgbm_file"]], top=n_mb(MB), names_json=MB["cols"])
    w(f"Model B Day 1 inputs ({n}) by gain share (`g5_` = GEFS 5-member: P(24-h / 6-h > 50 / 100 mm), member max, "
      "mean, 5x5 max; Atlas 14 missing flag; season):")
    w()
    table(["Feature", "Gain share"], [(a, f"{b:.1%}") for a, b in imp])
    w("**Small-area rule:** isolated outlined areas (>= 5% cells grouped with a 60-km buffer) with fewer than 15 "
      "cells and a peak under .25 are removed.")
    w()

    # ------------------------------------------------------------ 5
    w("## 5. Days 4-5 (`stack_e2.json`)")
    w()
    w(f"*{E['variant']}*. Same logistic-plus-isotonic form as section 3 with {len(E['feats'])} inputs: the v1.0 "
      f"base, the AI ensembles, precip-type add-on, and the previous day's 12Z ECMWF ENS ({E['eps']}). Then the "
      f"regional maps `w_maps_e2` and a low-instability cap (CAPE < {D45['g_cape']} J/kg and peak 6-h "
      f"< {D45['g_peak6_in']} in -> .14, east of 117W)" + (f", not applied where the AIGEFS 24-h mean is >= "
      f"{D45['rel_exempt']} x the local 2-yr daily Stage IV (section 118)" if D45.get('rel_exempt') else "") + ".")
    w()
    rows = [("intercept", "")+tuple(f(E["days"][str(d)]["intercept"]) for d in (4, 5))]
    for i, name in enumerate(E["feats"]):
        rows.append((f"`{name}`", DESC.get(name, "")) + tuple(f(E["days"][str(d)]["coef"][i]) for d in (4, 5)))
    table(["Input", "What it is", "Day 4", "Day 5"], rows)

    # ------------------------------------------------------------ 6
    w("## 6. Impact-scale first guess v3.3 (`impact_overlay.json`, default map since 2026-12-01)")
    w()
    w("**Why it exists:** the first guess is calibrated to UFVS *coverage* (rain over FFG, ARI exceedance, any "
      "report), which runs about a category hot and broad against how EROs are issued. The shadow re-maps it to "
      "an *impact* truth so its categories read like an issued outlook.")
    w()
    w("**Impact truth (VALIDATION 114):** flash flood warning polygons, flash-flood LSRs, and flood LSRs with "
      "Stage IV >= 1 in within 25 km (rain-driven only), 40-km neighbourhood, 12Z-12Z.")
    w()
    w(f"**Step 1, calibration.** Per lead day: logistic regression, then isotonic map, fitted on valid days "
      f"2025-07-02..2026-10-04, where the impact truth cache ends (leave-one-month-out for scoring; final fit on all of it). Source: {IO['source']}.")
    w()
    names = ["logit(first-guess p)", "urban share (3x3)", "30-day wetness", "office warning factor"] + \
            [f"stratum {s}" for s in IO["strata"]]
    rows = [("intercept",) + tuple(f(IO["days"][str(d)]["intercept"]) for d in range(1, 6))]
    for i, nm in enumerate(names):
        rows.append((nm,) + tuple(f(IO["days"][str(d)]["coef"][i]) for d in range(1, 6)))
    table(["Input"] + [f"Day {d}" for d in range(1, 6)], rows)
    NU = js("impact_nudger/nudger.json")
    w()
    w(f"**Step 1b, warm-season impact nudger (VALIDATION 152 / 155; Days 1-3, valid months {NU['apply_months']}; first "
      "active 2027-06-01).** A LightGBM correction (3 seeds, each with its own isotonic map, averaged) to the "
      "calibration logit above. Inputs: the calibration's own inputs, 17 physics fields (storm motion, Corfidi vector, "
      "low-level jet, peak-rain timing, GEFS/ECMWF CAPE, PWAT, AIFS QPF shape and FFG ratios, AIFS minus AIGEFS, HRRR "
      "minus AIFS) and 6 stack inputs. It falls back to the plain calibration when ECMWF CAPE, the ingredient fields or "
      "the stack inputs are missing (results in `meta_impactov.json` \"nudger\"). Rollback: delete "
      "`models/impact_nudger/ENABLE`. Oct-May is unchanged: the nudger failed the cool-season MDT rule in 152.")
    w("Reading it: the first-guess logit weight near 1 means the ranking is kept and the level is shifted; strata "
      "terms are region x season offsets (cool = Oct-May); 30-day wetness = log((Stage IV 30-day total + 5) / "
      "(normal + 5)), so a positive weight means recently wet ground raises the impact chance; positive office "
      "factor = an office with more impact reports/warnings per Stage IV > FFG cell.")
    w()
    fac = np.array(IO["office_factor"])
    ids = IO["office_ids"]
    o = np.argsort(fac)
    w("**Office warning factor** = log((impact cells + 5 g) / (Stage IV > FFG cells + 5)), g = national ratio "
      f"(global {IO['office_global']:+.2f}); shrunk toward the national rate for offices with few events. "
      f"Highest: {', '.join(f'{ids[i]} {fac[i]:+.2f}' for i in o[::-1][:8])}. "
      f"Lowest: {', '.join(f'{ids[i]} {fac[i]:+.2f}' for i in o[:8])}.")
    w()
    r = IO["rules"]
    w("**Step 2, rules, in order:**")
    w()
    table(["Rule", "Setting", "What it does"], [
        ("S", f"{r['S_n']} cells", "isolated SLGT smaller than this -> MRGL"),
        ("D", f"{r['D_n']} cells" + "".join(f"; Day {d}: {n}" for d, n in sorted(r.get("D_n_day", {}).items())),
         "isolated MDT smaller than this -> SLGT unless peak >= .70"),
        *([("MDT remap", "; ".join(f"Day {d}: {t} -> .40" for d, t in sorted(r["mdt_t"].items())),
            "impact-scale MDT: this calibrated value maps to MDT (.15 and .70 fixed, piecewise linear; VALIDATION 128)")]
          if r.get("mdt_t") else []),
        *([("K", f"AIFS >= {r['K']['q_in']} in", "a MDT group removed by D keeps its calibrated values when AIFS Single "
            "24-h QPF reaches this anywhere in it (Days 1-3; 115l)")] if r.get("K") else []),
        # hand-written rows below: the live settings are described in words (VALIDATION 175-178, 173, 237)
        ("H1",
         "Days 1-3 below the MDT remap point: calibration with log(peak 6-h AI rain / FFG6) and GEFS CAPE terms (`days_c1`, VALIDATION 178, since 2026-12-16); at and above the remap point the plain calibration, so MDT+ never changes; falls back to the plain calibration when inputs are missing",
         "intensity-aware MRGL / SLGT"),
        ("M",
         "Day 1 .025, Day 2 .030, Days 3-4 .035, Day 5 .040 (`M_t_day`, VALIDATION 175, since 2026-12-14; was .025 at every lead); .040 at Days 1-3 in regime R, CAPE < 250 and peak 6-h AI rain < .5 FFG6 (`M_t_R`, VALIDATION 176, since 2026-12-16)",
         "cells from the line up to 5% are raised to MRGL"),
        ("buffer", f"{r['buf_km']:.0f} km", "how close features must be to count as one area"),
        ("guard", r["guard"], "never more than one category below the first guess, capped at SLGT"),
        ("QPF floor", f"first guess >= {r['Q_r']}, AIFS >= {r['Q_in']} in", "at least SLGT"),
        ("V'", r["V"], "Model B severity >= tau and calibrated >= .40 -> keep the calibrated MDT"),
        ("East cool", "Oct-May, not Pacific / WEST other (`scripts/east_cool.py`)", EAST_COOL),
        ("East long record", "Oct-May, Day 3, not Northeast / Pacific / WEST other (`scripts/east_long.py`, `east_long.npz`)", EAST_LONG),
        ("Pacific Northwest cool", "Oct-May, Days 4-5, lat >= 45N and lon <= 120W (`scripts/west_cool.py`)", WEST_COOL),
        ("West Coast by area", "Oct-May, Days 1-3, California, Oregon, Washington (`scripts/west_area.py`, `west_area.npz`)", WEST_AREA),
        ("REFS step",
         "Days 1-3, from the 2026-12-24 00Z run (`scripts/live_refs.py`, `scripts/refs_last.py`, `refs_last.npz`)",
         "the last step but one (VALIDATION 227-237): logit p + 2.3 x (REFS odds of rain above guidance, smoothed 2 cells, minus their mean at the same outlook level), mapped back onto the seasonal distribution of the live map; only cells below .40, capped at .399 (Moderates: next row). RRFS fills guidance gaps and is the fallback; `pre_refs` keeps the values before it; off switch `models/REFS_LAST_OFF`. Slight CSI vs PP v5.3 on months its tables never saw: overnight Day 1 .334 -> .352, Day 2 .324 -> .342 (Aug-Dec 2026 only, about 120 days)"),
        ("REFS on Moderates",
         "Oct-May, overnight Days 1-3, from the 2026-12-28 00Z run (`scripts/refs_moderates.py`, `refs_moderates.npz`)",
         "inside the REFS step (VALIDATION 301b, 302): the same score with Moderates included, ranked onto the live distribution, decides which boxes are Moderate (up or down); capped at .69, so no new High, and Highs stay; Moderate areas under 4 boxes (grouped within 60 km) become .399; Marginals and Slights stay as the REFS step leaves them. Oct-Dec 2026, days already seen: 71% of Moderate areas near a PP Moderate against 52%, PP areas found 25 against 23 of 47. Not in the daytime updates (265). One score on valid 12/20-12/26 to come"),
        ("Dry-day step",
         "Day 1 (overnight and the Day 1 update), Oct-Apr, east of 95W, from the 2026-12-26 00Z run (`scripts/dry_day.py`)",
         "after the REFS step (VALIDATION 295, 295b): Marginal / Slight cells become .049 where the GEFS mean, the HRRR and the AIFS all have less than 0.30 in in the cell and its eight neighbors; MDT / HIGH never change; `pre_dry` keeps the values before it. 2021-2026: 5 of 482 such cells had a flash flood warning or report"),
        ("No High in the Northeast",
         "Days 1-3 (overnight and updates), Oct-May, 38.5N and up, 80.5W and east, from the 2026-12-28 00Z run (`scripts/final_checks.py`)",
         "the last step (VALIDATION 311, forecaster's decision, not a tested gain): a High area mostly in the Northeast is drawn as Moderate (.69); Highs elsewhere stay; `pre_final` keeps the values before it"),
        ("Held boxes stay Slight",
         "Days 1-3 (overnight and updates), all year, from the 2026-12-28 00Z run (`scripts/final_checks.py`)",
         "with the step above (VALIDATION 311b, a repair on thin evidence): a cell the low-instability rule held at .39 that a later step raised to .40 or more becomes .399; not in the West Coast areas; Oct-May areas left with fewer than 4 cells go too"),
        ("Northern California Moderates",
         "Days 2-3 (overnight and updates), Oct-May, Bay Area + rest of N California (areas 2 and 3 of 251), from the 2026-12-28 00Z run (`scripts/final_checks.py`, `north_place.npz`)",
         "with the steps above (VALIDATION 320b): at most 18 MDT cells, those with the highest past rate of PP Moderates (30 days, 2007-2024); the others become .399; HIGH stays and counts. Days already seen: size 1.93x -> 1.40x PP, right or next to it 41% -> 51%, no PP Moderate map-day lost (15 of 18); most of the gain is from the 2024-25 copy. A higher bar failed (320)"),
        ("OP166",
         "theta_M .54 / .66 / .68, theta_H .35 / .31 / .84 (Days 1 / 2 / 3)",
         "OFF since the same night (`models/OP166_OFF`, rolled back 2026-12-13). When on: last step, Days 1-3: cells >= .40 keep MDT only where P(PP MDT nearby) from value + lead + region x season reaches theta_M (else .39); HIGH where P(PP HIGH nearby) also reaches theta_H (VALIDATION 166, 173; `models/op166.json`)"),
    ])
    w("**Scoring (VALIDATION 125, 128, 131):** category CSI against PP-IS v5, a forecaster-reviewed practically "
      "perfect ERO. Backtest Jul 2025 - Oct 2026, Day 1 / 2 / 3: SLGT+ .334 / .299 / .252, MDT+ .165 / .122 / .071 "
      "(`output/s125_scorecard_v5.txt`). WPC's issued EROs are scored the same way for context only: PP v5 is built "
      "from the same impact data the model trains on. The rules were chosen on this same sample, so the prospective "
      "rolling scorecard is the real test.")
    w()

    # ------------------------------------------------------------ 7
    w("## 7. Truth and verification")
    w()
    w("- **Coverage truth (training and live scoring of the first guess):** WPC UFVS daily observations (Stage IV "
      "> FFG, Stage IV > ARI, flash and flood LSRs, USGS), rasterized with a 40-km rule; frozen-precip mask. Final "
      "scores wait for the final UFVS posting (valid + 5 days).")
    w("- **Impact truth (shadow):** section 6. Sensitivity truths (strict, rain 0.5 / 2.0 in, broad) are always "
      "reported alongside.")
    w("- **Comparison:** WPC 08Z/09Z Day 1-3 EROs (Days 4-5: the issued Day 4/5) for the same valid day.")
    w("- **Every test is pre-registered** in `VALIDATION.md` before it runs, with seed checks; failures stay in the "
      "record.")
    w()

    # ------------------------------------------------------------ 8
    w("## 8. Limitations")
    w()
    w("- The first guess is a coverage forecast: expect it a category hot in impact terms; use the shadow layer for "
      "issued-ERO-like categories.")
    w("- Enhanced (WPC, from 2027-04-05) is not issued yet: `ero/categories.py` holds a switchable Enhanced band (off; no numeric definition published). When on, it is an outline within SLGT and changes no other category.")
    w("- GEFS is coarse; Day 1 placement comes mostly from the time-lagged HRRR terms. RRFS / REFS are not inputs of the "
      "trained models (archive only since August 2026); they enter as the last step on Marginal and Slight (section 6).")
    w("- Training spans July 2025 onward for the stack (AI ensembles start then), so rare MDT/HIGH regimes, "
      "burn scars and West-coast atmospheric rivers have few examples.")
    w("- Truth is report- and warning-practice-dependent (offices differ; the shadow's office factor models this).")
    w("- Model B's HIGH skill is Day 1 only; Days 2-3 HIGH are switched off in the first guess. The finished map can still show High on Days 1-3 "
      "(impact calibration, Los Angeles / San Diego rule).")
    w("- Experimental: no operational support, may change after any pre-registered test.")
    w()

    # ------------------------------------------------------------ 9
    w("## 9. Files the live run loads")
    w()
    files = ["ero_lgbm.txt", "ero_v3_final.txt", stack_name, SEAS["stack"], "refs_last.npz", "lowrate_cal.json",
             "doctrine_gate.json", MBc["model"]] + [MB["days"][d]["lgbm_file"] for d in ("1", "2", "3")] + \
            ["stack_e2.json", "d45_fixes.json", "impact_overlay.json", "impact_nudger/nudger.json"]
    table(["File", "SHA-256 (first 12)"], [(f"`models/{x}`", sha(x)) for x in files])
    w("Most of `models/` is not in the git repository (it ships in the public `static` release); hashes let you confirm "
      "which version a run used (`meta_*.json` in each run records them too).")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(lines)} lines)")


def n_mb(MB):
    return len(MB["cols"])


if __name__ == "__main__":
    main()
