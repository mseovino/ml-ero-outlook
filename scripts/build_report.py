"""Build output/report/ml_ero_performance.html from output/report/report_data.json (inline SVG charts, no libraries)."""
import html
import json

from ero import config as C

D = json.loads((C.OUTPUT / "report" / "report_data.json").read_text())
OUT = C.OUTPUT / "report" / "ml_ero_performance.html"

S = {"MLC": "var(--accent)", "ML": "var(--s1)", "WPC": "var(--s2)", "CSU_UFVS": "var(--s3)", "CSU": "var(--s4)"}
NAMES = {"MLC": "ML as categories", "ML": "ML blend", "WPC": "WPC ERO", "CSU_UFVS": "CSU-MLP 2022 UFVS", "CSU": "CSU-MLP 2022"}
esc = html.escape
REGION_NAMES = {"PCST": "Pacific Coast", "SW": "Southwest", "ROCK": "Rockies", "NGP": "Northern Plains",
                "SGP": "Southern Plains", "MDWST": "Midwest", "SE": "Southeast", "NE": "Northeast"}


def pct(x):
    return f"{100 * x:.0f}%"


def legend(keys, extra=""):
    items = "".join(f'<span class="lg"><i style="background:{S[k]}"></i>{NAMES[k]}</span>' for k in keys)
    return f'<div class="legend">{items}{extra}</div>'


def grouped_bars(groups, series, values, vmax, fmt, title, ref=None, height=220):
    """groups: x labels; values[(group, series)] -> number."""
    W, H, L, B, T = 560, height, 44, 30, 12
    pw, ph = W - L - 10, H - B - T
    gw = pw / len(groups)
    bw = min(34, (gw - 18) / len(series))
    y = lambda v: T + ph * (1 - v / vmax)
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{esc(title)}">']
    for k in range(5):
        v = vmax * k / 4
        out.append(f'<line class="grid" x1="{L}" x2="{W - 10}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>'
                   f'<text class="tick" x="{L - 6}" y="{y(v) + 4:.1f}" text-anchor="end">{fmt(v)}</text>')
    if ref is not None:
        out.append(f'<line class="ref" x1="{L}" x2="{W - 10}" y1="{y(ref):.1f}" y2="{y(ref):.1f}"/>')
    for gi, g in enumerate(groups):
        x0 = L + gi * gw + (gw - bw * len(series) - 2 * (len(series) - 1)) / 2
        for si, s in enumerate(series):
            v = values.get((g, s))
            if v is None:
                continue
            x = x0 + si * (bw + 2)
            top = y(max(v, 0))
            hgt = max(abs(y(0) - y(v)), 1)
            out.append(f'<path class="bar" fill="{S[s]}" d="M{x:.1f},{y(0):.1f} V{top + 4:.1f} q0,-4 4,-4 H{x + bw - 4:.1f} '
                       f'q4,0 4,4 V{y(0):.1f} Z"><title>{esc(NAMES[s])}, {esc(g)}: {fmt(v)}</title></path>')
            out.append(f'<text class="val" x="{x + bw / 2:.1f}" y="{top - 5:.1f}" text-anchor="middle">{fmt(v)}</text>')
        out.append(f'<text class="xl" x="{L + gi * gw + gw / 2:.1f}" y="{H - 8}" text-anchor="middle">{esc(g)}</text>')
    out.append(f'<line class="axis" x1="{L}" x2="{W - 10}" y1="{y(0):.1f}" y2="{y(0):.1f}"/></svg>')
    return "".join(out)


def table(headers, rows):
    th = "".join(f"<th>{esc(h)}</th>" for h in headers)
    tr = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="tbl"><table><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>'


def takeaway(text):
    return f'<p class="take"><span>What this shows</span>{text}</p>'


def details(summary, inner):
    return f"<details><summary>{esc(summary)}</summary>{inner}</details>"


# ---------- 1. headline skill ----------
hl = {(r["period"], r["day"]): r for r in D["headline"]}
skill_cards = []
for period, label in (("2026", "2026 (Jan–Oct; holdout, re-scored on corrected truth)"), ("2025", "2025 forward test")):
    vals = {}
    for d in (1, 2, 3):
        r = hl[(period, d)]
        vals[(f"Day {d}", "MLC")] = r["bss_ml_cat"]
        vals[(f"Day {d}", "ML")] = r["bss_ml"]
        vals[(f"Day {d}", "WPC")] = r["bss_wpc_best"]
    vmax = 0.14
    svg = grouped_bars([f"Day {d}" for d in (1, 2, 3)], ["MLC", "ML", "WPC"], vals, vmax, lambda v: f"{v:.3f}",
                       f"Brier skill score {period}")
    rows = [[f"Day {d}", f"{hl[(period, d)]['bss_ml_cat']:.3f}", f"{hl[(period, d)]['bss_ml']:.3f}",
             f"{hl[(period, d)]['bss_wpc_best']:.3f}", f"{hl[(period, d)]['bss_wpc_issued']:.3f}",
             pct(hl[(period, d)]["pct_days_mlcat_better"]), pct(hl[(period, d)]["p_mlcat_better"]),
             hl[(period, d)]["n_days"]] for d in (1, 2, 3)]
    skill_cards.append(f'<figure class="card"><figcaption><b>{esc(label)}</b></figcaption>{svg}'
                       + details("Show numbers", table(["Lead", "ML as categories", "ML continuous", "WPC (best-case)",
                                                        "WPC (as issued)", "Days ML-cat better",
                                                        "Confidence ML-cat > WPC", "Days"], rows)) + "</figure>")

# ---------- 2. share of days with a better score than WPC (UFVS only; context, not a ranking) ----------
beat = ""
if D.get("site"):
    vals = {}
    rows = []
    ml_same = {}
    for r in D["site_ml"]:
        ml_same.setdefault(r["day"], []).append((r["n"], r["pct_mlcat_better"]))
    for r in D["site"]:
        d = r["day"]
        n_ml = sum(n for n, _ in ml_same.get(d, []))
        p_ml = sum(n * p for n, p in ml_same.get(d, [])) / max(n_ml, 1)
        vals[(f"Day {d}", "ML")] = p_ml
        vals[(f"Day {d}", "CSU_UFVS")] = r.get("pct_CSU_UFVS_better")
        vals[(f"Day {d}", "CSU")] = r.get("pct_CSU_better")
        rows.append([f"Day {d}", pct(p_ml), pct(r.get("pct_CSU_UFVS_better", float("nan"))),
                     pct(r.get("pct_CSU_better", float("nan"))), r["n_days"],
                     f'{r.get("mean_bss_WPC", float("nan")):.3f}', f'{r.get("mean_bss_CSU_UFVS", float("nan")):.3f}',
                     f'{r.get("mean_bss_CSU", float("nan")):.3f}'])
    svg = grouped_bars([f"Day {d}" for d in (1, 2, 3)], ["ML", "CSU_UFVS", "CSU"], vals, 1.0, pct,
                       "Share of days better than WPC", ref=0.5, height=240)
    mlv = [vals[(f"Day {d}", "ML")] for d in (1, 2, 3)]
    csu_v = [vals[(f"Day {d}", k)] for d in (1, 2, 3) for k in ("CSU_UFVS", "CSU") if vals.get((f"Day {d}", k)) is not None]
    take_csu = takeaway(
        f"Scored on UFVS observations alone, the ML had the better score on {pct(min(mlv))}–{pct(max(mlv))} of the same days and the two "
        f"CSU-MLP versions on {pct(min(csu_v))}–{pct(max(csu_v))}. This is context, not a ranking: UFVS does not measure impacts, which "
        f"is what WPC issues for, and the ML was trained on the same kind of observations. Indicative only: WPC’s site may score CSU and its own outlook against different "
        f"observation sets, and its Day 2–3 scores come from the fresher 21Z issuance.")
    beat = (f'<figure class="card wide"><figcaption><b>Share of days each system scored better than WPC</b>'
            f'<span class="sub">Same sample of {D["site"][0]["n_days"]} random days, 2025–2026. Dashed line = a coin flip.</span>'
            f'</figcaption>{take_csu}{legend(["ML", "CSU_UFVS", "CSU"])}{svg}'
            + details("Show numbers", table(["Lead", "ML blend", "CSU 2022 UFVS", "CSU 2022", "Days",
                                             "Mean daily BSS WPC*", "CSU UFVS*", "CSU*"], rows)
                      + '<p class="note">* As printed on WPC’s verification images. WPC’s Day 2–3 images score its '
                        '21Z issuance; CSU and the ML use the 00Z GEFS.</p>') + "</figure>")

# ---------- 3. category reliability ----------
BANDS = {"MRGL": (0.05, 0.15), "SLGT": (0.15, 0.40), "MDT": (0.40, 0.70)}


def reliability(day):
    W, H, L, T = 560, 210, 64, 10
    pw = W - L - 20
    x = lambda v: L + pw * min(v, 0.8) / 0.8
    rowsrc = [("ML", "ours"), ("WPC", "ours"), ("CSU_UFVS", "site"), ("CSU", "site")]
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Observed frequency in each category, Day {day}">']
    for k in range(5):
        v = 0.2 * k
        out.append(f'<line class="grid" x1="{x(v):.1f}" x2="{x(v):.1f}" y1="{T}" y2="{H - 28}"/>'
                   f'<text class="tick" x="{x(v):.1f}" y="{H - 12}" text-anchor="middle">{pct(v)}</text>')
    for ci, (cat, (lo, hi)) in enumerate(BANDS.items()):
        yc = T + 22 + ci * 58
        out.append(f'<rect class="band" x="{x(lo):.1f}" y="{yc - 18}" width="{x(hi) - x(lo):.1f}" height="36" rx="4"/>'
                   f'<text class="xl" x="{L - 8}" y="{yc + 4}" text-anchor="end">{cat}</text>')
        for si, (src, kind) in enumerate(rowsrc):
            if kind == "ours":
                v = [r for r in D["rings"] if r["period"] == "2026" and r["day"] == day and r["source"] == src and r["cat"] == cat]
            else:
                v = [r for r in D.get("site_rings", []) if r["source"] == src and r["day"] == day and r["cat"] == cat]
            if not v:
                continue
            ov = v[0]["obs"]
            yy = yc - 12 + si * 8
            out.append(f'<circle cx="{x(ov):.1f}" cy="{yy}" r="5" fill="{S[src]}" class="dot">'
                       f'<title>{esc(NAMES[src])}, {cat}: observed {pct(ov)} (target {pct(lo)}–{pct(hi)})</title></circle>')
    out.append("</svg>")
    return "".join(out)


cal = [(NAMES[r["source"]], r["day"], r["cat"], r["obs"]) for r in D["rings"] if r["period"] == "2026" and r["cat"] in BANDS]
cal += [(NAMES[r["source"]], r["day"], r["cat"], r["obs"]) for r in D.get("site_rings", []) if r["cat"] in BANDS
        and r["source"] != "WPC"]
low_cats = [c for c in cal if c[2] in ("MRGL", "SLGT")]
outside = [c for c in low_cats if not BANDS[c[2]][0] <= c[3] <= BANDS[c[2]][1]]
mdt = {}
for name, day, cat, obs in cal:
    if cat == "MDT":
        mdt.setdefault(name, []).append(obs)
take_rel = takeaway(
    ("Marginal and Slight areas verify inside their official ranges for every system at every lead. " if not outside else
     "Marginal and Slight areas verify inside their official ranges except "
     + ", ".join(f"{n} Day {d} {c} ({pct(o)})" for n, d, c, o in outside) + ". ")
    + "Moderate areas are rarer, so their numbers rest on few days: "
    + "; ".join(f"{n} {pct(min(v))}" + (f"–{pct(max(v))}" if len(v) > 1 else "") for n, v in mdt.items())
    + " against a 40–70% target.")
rel_rows = []
for r in D["rings"]:
    if r["period"] == "2026" and r["cat"] in BANDS:
        rel_rows.append([f"Day {r['day']}", NAMES[r["source"]], r["cat"], pct(r["obs"]), f"{r['area_pct']:.2f}%"])
for r in D.get("site_rings", []):
    rel_rows.append([f"Day {r['day']}", NAMES[r["source"]] + " (site)", r["cat"], pct(r["obs"]), "—"])
rel = ('<figure class="card wide"><figcaption><b>Do the categories mean what they say?</b><span class="sub">Observed '
       'flooding inside each category vs its official range (shaded). Dots inside the band are well calibrated; right of '
       'it means the area was drawn too small, left means too big.</span></figcaption>'
       + take_rel + legend(["ML", "WPC", "CSU_UFVS", "CSU"]) + '<div class="tabs" role="tablist">'
       + "".join(f'<button role="tab" id="rel{d}" aria-selected="{"true" if d == 1 else "false"}" data-day="{d}">Day {d}</button>'
                 for d in (1, 2, 3)) + "</div>"
       + "".join(f'<div class="relpane" data-day="{d}" {"" if d == 1 else "hidden"}>{reliability(d)}</div>' for d in (1, 2, 3))
       + details("Show numbers", table(["Lead", "Source", "Category", "Observed", "Area of CONUS land"], rel_rows))
       + '<p class="note">ML and WPC: 2026 holdout, our scorer. CSU: mean fractional coverage printed on WPC’s images for the '
         'sample days.</p></figure>')

# ---------- 4. month by month ----------
def months_chart(day):
    ms = sorted({r["month"] for r in D["months"] if r["day"] == day})
    data = {(r["month"], r["day"]): r for r in D["months"]}
    W, H, L, B, T = 1080, 220, 44, 34, 12
    pw, ph = W - L - 10, H - B - T
    vmin, vmax = -0.1, 0.25
    y = lambda v: T + ph * (vmax - max(min(v, vmax), vmin)) / (vmax - vmin)
    step = pw / max(len(ms), 1)
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Monthly skill Day {day}">']
    for v in (-0.1, 0, 0.1, 0.2):
        out.append(f'<line class="{"axis" if v == 0 else "grid"}" x1="{L}" x2="{W - 10}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>'
                   f'<text class="tick" x="{L - 6}" y="{y(v) + 4:.1f}" text-anchor="end">{v:.1f}</text>')
    for src, key in (("WPC", "bss_wpc"), ("ML", "bss_ml")):
        pts = [(L + (i + 0.5) * step, y(data[(m, day)][key])) for i, m in enumerate(ms)]
        out.append('<polyline class="line" stroke="' + S[src] + '" points="' + " ".join(f"{a:.1f},{b:.1f}" for a, b in pts) + '"/>')
        for (a, b), m in zip(pts, ms):
            out.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="4" fill="{S[src]}" class="dot"><title>{NAMES[src]} '
                       f'{m // 100}-{m % 100:02d}: BSS {data[(m, day)][key]:.3f}</title></circle>')
    for i, m in enumerate(ms):
        if m % 100 in (1, 4, 7, 10):
            out.append(f'<text class="tick" x="{L + (i + 0.5) * step:.1f}" y="{H - 10}" text-anchor="middle">'
                       f'{["Jan", "Apr", "Jul", "Oct"][(m % 100 - 1) // 3]} {m // 100}</text>')
    out.append("</svg>")
    return "".join(out)


import statistics as _st
warm = [r["bss_ml"] - r["bss_wpc"] for r in D["months"] if r["month"] % 100 in (5, 6, 7, 8, 9)]
cool = [r["bss_ml"] - r["bss_wpc"] for r in D["months"] if r["month"] % 100 not in (5, 6, 7, 8, 9)]
take_mon = takeaway(
    f"The lead is steady rather than driven by a few months. It is largest in the cool season (average "
    f"+{_st.mean(cool):.3f}) and smallest in May–September (+{_st.mean(warm):.3f}), when isolated convection keeps both "
    f"outlooks’ skill low. The last point (October 2026) covers only a few days.")
wins = {}
for r in D["months"]:
    wins.setdefault(r["day"], []).append(r["bss_ml"] > r["bss_wpc"])
mon = ('<figure class="card wide"><figcaption><b>Month by month, 2025–2026</b><span class="sub">Brier skill score per '
       'month (higher is better). ' + "; ".join(f"Day {d}: ML ahead in {sum(w)} of {len(w)} months" for d, w in sorted(wins.items()))
       + '.</span></figcaption>' + take_mon + legend(["ML", "WPC"]) + '<div class="tabs" role="tablist">'
       + "".join(f'<button role="tab" id="mon{d}" aria-selected="{"true" if d == 2 else "false"}" data-day="{d}">Day {d}</button>'
                 for d in (1, 2, 3)) + "</div><div class='scroll'>"
       + "".join(f'<div class="monpane" data-day="{d}" {"" if d == 2 else "hidden"}>{months_chart(d)}</div>' for d in (1, 2, 3))
       + "</div></figure>")

# ---------- 5. big days ----------
big_rows = []
for r in sorted(D["bigdays"], key=lambda r: (r["subset"] != "Verified like a Moderate (PP ≥ 40%)", r["subset"], r["period"], r["day"])):
    if r["subset"] == "All days":
        continue
    big_rows.append([esc(r["subset"]), r["period"], f"Day {r['day']}", r["n"], pct(r["pct_ml_better"]),
                     f"{100 * r['rel_brier']:+.1f}%", pct(r["wpc_had_mdt"]), pct(r["ml_had_mdt"])])
def _bd(sub, per, day):
    return next((r for r in D["bigdays"] if r["subset"] == sub and r["period"] == per and r["day"] == day), None)


MOD = "Verified like a Moderate (PP \u2265 40%)"
m26 = [_bd(MOD, "2026", d) for d in (1, 2, 3)]
m25 = [_bd(MOD, "2025", d) for d in (1, 2, 3)]
n_high = sum(r["n"] for r in D["bigdays"] if r["subset"].startswith("Verified like a High") and r["day"] == 1)
h26 = next((r for r in D["bigdays"] if r["subset"].startswith("Verified like a High") and r["period"] == "2026"
            and r["day"] == 1), None)
take_big = takeaway(
    f"About {m25[0]['n']} days a year verify like a Moderate, far more than WPC issues one. On those days the ML is better "
    f"{pct(min(r['pct_ml_better'] for r in m25 + m26))}–{pct(max(r['pct_ml_better'] for r in m25 + m26))} of the time and "
    f"had a Moderate on the map more often than WPC at every lead (Day 1, 2026: {pct(m26[0]['ml_had_mdt'])} vs "
    f"{pct(m26[0]['wpc_had_mdt'])}), though it also draws Moderates more often overall. Day 1 in 2026 was a toss-up "
    f"({pct(m26[0]['pct_ml_better'])}). Only {n_high} days verified like a High, too few to rank the two"
    + (f"; on the 2026 Day 1 ones the ML’s error was {'lower' if h26['rel_brier'] > 0 else 'higher'} than WPC’s "
       f"({h26['n']} days)." if h26 else "."))
big = ('<figure class="card wide"><figcaption><b>On the days that matter</b><span class="sub">“Verified like a Moderate/High” '
       'uses only what happened: UFVS observations smoothed (~125 km) into a practically-perfect field reaching 40% / 70%, '
       'so days WPC under-called are included. The ML is drawn as categories here (fair format). “Brier gain” = how much lower the ML’s error was than WPC’s on those days. '
       '“Had MDT+” = a Moderate or High anywhere on that day’s map.</span></figcaption>'
       + take_big + table(["Days", "Period", "Lead", "Count", "Days ML better", "Brier gain vs WPC", "WPC had MDT+",
                           "ML had MDT+"],
               big_rows) + "</figure>")

# ---------- 6. regions ----------
def region_chart(day):
    rr = [r for r in D["regions"] if r["period"] == "2026" and r["day"] == day]
    order = ["PCST", "SW", "ROCK", "NGP", "SGP", "MDWST", "SE", "NE"]
    vals = {}
    for r in rr:
        vals[(r["region"], "ML")] = r["bss_ml"]
        vals[(r["region"], "WPC")] = r["bss_wpc"]
    import math
    vmax = max(0.08, math.ceil(max(v for v in vals.values()) * 1.1 / 0.04) * 0.04)  # ticks on 0.01/0.02 steps
    clipped = {k: max(v, 0) for k, v in vals.items()}
    return grouped_bars([o for o in order if (o, "ML") in vals], ["ML", "WPC"], clipped, vmax,
                        lambda v: f"{v:.2f}", f"Regional skill Day {day}", height=230)


ahead = {d: [r["region"] for r in D["regions"] if r["period"] == "2026" and r["day"] == d and r["bss_ml"] > r["bss_wpc"]]
         for d in (1, 2, 3)}
behind1 = [r["region"] for r in D["regions"] if r["period"] == "2026" and r["day"] == 1 and r["bss_ml"] <= r["bss_wpc"]]
_gap = {}
for r in D["regions"]:
    if r["period"] == "2026":
        _gap.setdefault(r["region"], []).append(r["bss_ml"] - r["bss_wpc"])
_and = lambda xs: xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]
top_reg = sorted(_gap, key=lambda k: -sum(_gap[k]) / len(_gap[k]))[:2]
take_reg = takeaway(
    f"The ML leads in {len(ahead[1])}, {len(ahead[2])} and {len(ahead[3])} of 8 regions for Days 1–3. Its biggest edge "
    f"(averaged over Days 1–3) is in the {' and '.join(REGION_NAMES[r] for r in top_reg)}"
    + (f"; WPC is ahead at Day 1 in the {_and([REGION_NAMES[b] for b in behind1])}." if behind1 else "."))
reg_rows = [[r["region"], f"Day {r['day']}", f"{r['bss_ml']:.3f}", f"{r['bss_wpc']:.3f}"]
            for r in D["regions"] if r["period"] == "2026"]
regs = ('<figure class="card wide"><figcaption><b>By region, 2026</b><span class="sub">Brier skill score in the '
        'CSU-MLP regions (negative values drawn at zero; see numbers).</span></figcaption>' + take_reg + legend(["ML", "WPC"])
        + '<div class="tabs" role="tablist">'
        + "".join(f'<button role="tab" id="reg{d}" aria-selected="{"true" if d == 1 else "false"}" data-day="{d}">Day {d}</button>'
                  for d in (1, 2, 3)) + "</div>"
        + "".join(f'<div class="regpane" data-day="{d}" {"" if d == 1 else "hidden"}>{region_chart(d)}</div>' for d in (1, 2, 3))
        + details("Show numbers", table(["Region", "Lead", "ML", "WPC (best-case)"], reg_rows)) + "</figure>")

h26 = [hl[("2026", d)] for d in (1, 2, 3)]
gap26 = [h["bss_ml"] - h["bss_wpc_best"] for h in h26]
gap25 = [hl[("2025", d)]["bss_ml"] - hl[("2025", d)]["bss_wpc_best"] for d in (1, 2, 3)]
iss26 = [h["bss_ml"] - h["bss_wpc_issued"] for h in h26]
gapc26 = [h["bss_ml_cat"] - h["bss_wpc_best"] for h in h26]
take_skill = takeaway(
    f"Drawn as categories like the ERO (the fair comparison), the ML’s UFVS score differs from WPC’s best-case categories by "
    f"{gapc26[0]:+.3f}, {gapc26[1]:+.3f} and {gapc26[2]:+.3f} at Days 1–3 in 2026. The ML is trained on this kind of observation and WPC "
    f"issues for impacts, so this does not show which outlook is better. Its continuous probabilities score higher still, partly "
    f"because the Brier score rewards continuous probabilities over four categories.")
lead_line = " · ".join(f"Day {d}: {h['bss_ml']:.3f} vs {h['bss_wpc_best']:.3f}" for d, h in zip((1, 2, 3), h26))

page = f"""<title>ML ERO Scorecard</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Sans+Condensed:wght@600&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
/* Layout: a verification scorecard - one-column reading width with full-width chart cards, like a forecast-desk briefing */
:root {{
  --bg:#f6f7f5; --surface:#fcfcfb; --fg:#14181c; --fg2:#4d545b; --muted:#80868c; --grid:#e3e5e1; --axis:#c3c6c0;
  --band:#e6efe3; --line:rgba(20,24,28,.10); --accent:#1c5cab;
  --s1:#2a78d6; --s2:#eb6834; --s3:#1baf7a; --s4:#eda100;
  --display:"IBM Plex Sans Condensed","Arial Narrow",system-ui,sans-serif; --body:"IBM Plex Sans",system-ui,-apple-system,"Segoe UI",sans-serif;
  --mono:"IBM Plex Mono",ui-monospace,Consolas,monospace;
}}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{
  --bg:#111315; --surface:#1a1a19; --fg:#f4f5f2; --fg2:#c3c2b7; --muted:#8d9195; --grid:#2c2c2a; --axis:#45463f;
  --band:#1f2c22; --line:rgba(255,255,255,.10); --accent:#86b6ef;
  --s1:#3987e5; --s2:#d95926; --s3:#199e70; --s4:#c98500; color-scheme:dark; }} }}
:root[data-theme="dark"] {{
  --bg:#111315; --surface:#1a1a19; --fg:#f4f5f2; --fg2:#c3c2b7; --muted:#8d9195; --grid:#2c2c2a; --axis:#45463f;
  --band:#1f2c22; --line:rgba(255,255,255,.10); --accent:#86b6ef;
  --s1:#3987e5; --s2:#d95926; --s3:#199e70; --s4:#c98500; color-scheme:dark; }}
body {{ background:var(--bg); color:var(--fg); font:15px/1.55 var(--body); }}
main {{ max-width:1120px; margin:0 auto; padding-inline:max(16px,3vw); padding-block:28px 64px; display:grid; gap:22px; }}
header {{ display:grid; gap:10px; max-width:72ch; }}
.eyebrow {{ font:500 12px/1 var(--mono); letter-spacing:.08em; text-transform:uppercase; color:var(--muted); }}
h1 {{ font:600 clamp(28px,4.6vw,44px)/1.05 var(--display); margin:0; text-wrap:balance; letter-spacing:-.01em; }}
h2 {{ font:600 22px/1.2 var(--display); margin:12px 0 0; text-wrap:balance; }}
p {{ margin:0; color:var(--fg2); max-width:72ch; }}
.verdict {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,230px),1fr)); gap:12px; }}
.v {{ background:var(--surface); border:1px solid var(--line); border-radius:10px; padding:14px 16px; display:grid; gap:4px; }}
.v .k {{ font:500 12px/1.2 var(--mono); color:var(--muted); text-transform:uppercase; letter-spacing:.06em; }}
.v .n {{ font:600 30px/1.1 var(--display); font-variant-numeric:tabular-nums; }}
.v .n small {{ font:500 15px var(--body); color:var(--fg2); }}
.v .d {{ font-size:13px; color:var(--fg2); }}
.pair {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr)); gap:16px; }}
figure.card {{ margin:0; background:var(--surface); border:1px solid var(--line); border-radius:10px; padding:16px; display:grid; gap:10px; min-width:0; }}
figcaption {{ display:grid; gap:2px; }} figcaption b {{ font-weight:600; }} .sub {{ font-size:13px; color:var(--fg2); }}
svg {{ width:100%; height:auto; display:block; font-family:var(--body); }}
.scroll {{ overflow-x:auto; }} .scroll svg {{ min-width:720px; }}
.grid {{ stroke:var(--grid); stroke-width:1; }} .axis {{ stroke:var(--axis); stroke-width:1; }}
.ref {{ stroke:var(--fg2); stroke-width:1.5; stroke-dasharray:5 4; }}
.tick {{ fill:var(--muted); font-size:11px; font-variant-numeric:tabular-nums; }}
.xl {{ fill:var(--fg2); font-size:12px; font-weight:500; }} .val {{ fill:var(--fg); font-size:11px; font-variant-numeric:tabular-nums; }}
.bar {{ stroke:var(--surface); stroke-width:1; }} .bar:hover, .dot:hover {{ opacity:.8; }}
.line {{ fill:none; stroke-width:2; }} .dot {{ stroke:var(--surface); stroke-width:2; }} .band {{ fill:var(--band); }}
.legend {{ display:flex; flex-wrap:wrap; gap:6px 16px; font-size:13px; color:var(--fg2); }}
.lg {{ display:inline-flex; align-items:center; gap:6px; }} .lg i {{ width:12px; height:12px; border-radius:3px; display:inline-block; }}
.tabs {{ display:flex; gap:6px; }}
.tabs button {{ font:500 13px var(--body); padding:5px 12px; border-radius:999px; border:1px solid var(--line); background:transparent; color:var(--fg2); cursor:pointer; }}
.tabs button[aria-selected="true"] {{ background:var(--fg); color:var(--bg); border-color:var(--fg); }}
.tabs button:focus-visible, summary:focus-visible {{ outline:2px solid var(--accent); outline-offset:2px; }}
details summary {{ cursor:pointer; font-size:13px; color:var(--accent); }}
.tbl {{ overflow-x:auto; margin-top:8px; }}
table {{ border-collapse:collapse; font-size:13px; font-variant-numeric:tabular-nums; min-width:100%; }}
th, td {{ text-align:left; padding:6px 10px; border-bottom:1px solid var(--line); white-space:nowrap; }}
th {{ font-weight:600; color:var(--fg2); }}
.note {{ font-size:12.5px; color:var(--muted); margin-top:6px; }}
.take {{ font-size:14px; color:var(--fg); max-width:none; background:var(--bg); border:1px solid var(--line); border-radius:8px; padding:10px 12px; }}
.take span {{ display:block; font:500 11px/1.4 var(--mono); letter-spacing:.07em; text-transform:uppercase; color:var(--muted); margin-bottom:2px; }}
ul.caveats {{ margin:0; padding-left:20px; color:var(--fg2); display:grid; gap:6px; max-width:80ch; }}
code {{ font-family:var(--mono); font-size:.9em; }}
</style>
<main>
<header>
  <span class="eyebrow">Excessive Rainfall Outlook · verification against WPC UFVS</span>
  <h1>The ML first guess scored on UFVS observations</h1>
  <p>WPC’s outlook is shown for context only: it is issued for impacts, which UFVS does not measure, and the ML was trained on the
  same kind of observations it is scored on here. The ML’s full probabilities score higher, but part of that is the format:
  the Brier score favors continuous probabilities over four categories.</p>
</header>

<section class="verdict" aria-label="Headline numbers">
  <div class="v"><span class="k">Day 1 · 2026</span><span class="n">{h26[0]['bss_ml_cat']:.3f} <small>vs {h26[0]['bss_wpc_best']:.3f}</small></span><span class="d">Brier skill, ML as categories vs WPC best-case. ML better on {pct(h26[0]['pct_days_mlcat_better'])} of days.</span></div>
  <div class="v"><span class="k">Day 2 · 2026</span><span class="n">{h26[1]['bss_ml_cat']:.3f} <small>vs {h26[1]['bss_wpc_best']:.3f}</small></span><span class="d">ML better on {pct(h26[1]['pct_days_mlcat_better'])} of days.</span></div>
  <div class="v"><span class="k">Day 3 · 2026</span><span class="n">{h26[2]['bss_ml_cat']:.3f} <small>vs {h26[2]['bss_wpc_best']:.3f}</small></span><span class="d">ML better on {pct(h26[2]['pct_days_mlcat_better'])} of days.</span></div>
  <div class="v"><span class="k">How sure is the difference?</span><span class="n">UFVS only <small>not impacts</small></span><span class="d">Block-bootstrap share of samples with the higher UFVS score for the categorical ML in 2026: {pct(h26[0]['p_mlcat_better'])}, {pct(h26[1]['p_mlcat_better'])}, {pct(h26[2]['p_mlcat_better'])} for Days 1–3.</span></div>
</section>

<h2>Overall skill</h2>
<p>Brier skill score against a smoothed local climatology. 0 = no better than climatology; higher is better.
“WPC best-case” gives each WPC category the flood frequency it actually verified at, which flatters WPC.</p>
{legend(["ML", "WPC"])}
{take_skill}
<div class="pair">{''.join(skill_cards)}</div>

<h2>ML, WPC and CSU-MLP</h2>
<p>CSU-MLP scores come from WPC’s own verification images (read automatically, checked against hand-read values).
To compare across scorers, each system is measured by the share of the same days on which its UFVS score was higher than WPC’s.</p>
{beat}

<h2>Calibration by category</h2>
{rel}

<h2>Consistency</h2>
{mon}
{big}
{regs}

<h2>What to keep in mind</h2>
<ul class="caveats">
  <li>Truth is WPC’s UFVS (Stage IV &gt; FFG, Stage IV &gt; 5-yr ARI, flood LSRs, USGS) on a 0.5° grid, with Stage IV observations removed where MRMS shows the day’s precipitation fell mostly as snow, sleet or freezing rain (1.5% of observed cells). Our scorer reproduces WPC’s own bulk Marginal and Slight coverage to within ~0.3 points under both of WPC’s observation definitions; scored against Stage IV &gt; FFG only, the ranking is the same.</li>
  <li>59 of the 63 days missing from WPC’s Day 1 UFVS files were recovered from the identical copies WPC publishes for Days 2–5 (checked byte-for-byte against Day 1 files on 30 other days, plus a Stage IV sanity check). Four days remain missing.</li>
  <li>The CSU-MLP comparison uses the scores printed on WPC’s verification images, and those images may score CSU and the ERO against different observation sets. Treat that section as indicative only; a proper comparison needs CSU’s probability grids. WPC’s Day 2–3 images also score its 21Z issuance, 12 hours fresher than the 00Z GEFS behind CSU and the ML.</li>
  <li>Headline cards, the CSU comparison and the big-day table use the ML drawn as categories (the fair format). The month, region and calibration charts use its continuous probabilities, which flatter it somewhat.</li>
  <li>Moderate and High areas are rare; their numbers rest on few days.</li>
  <li>The ML follows GEFS. On tropical landfalls where GEFS is weak or misplaced (e.g. Isaias, Oct 2026: about 40 kt weaker and 100 n mi west of NHC), it inherits that error. NHC-track inputs are planned.</li>
</ul>
<p class="note">Models: v1.0 blend (50/50 of a 31-member GEFS model and a reforecast + Stage IV model). 2025 = forward test (trained through May 2024); 2026 = holdout, Jan 1 – Oct 4 (scored once for v1.0; numbers here use the corrected truth).</p>
</main>
<script>
for (const grp of ["rel", "mon", "reg"]) {{
  const btns = document.querySelectorAll(`button[id^="${{grp}}"]`);
  const panes = document.querySelectorAll(`.${{grp}}pane`);
  btns.forEach(b => b.addEventListener("click", () => {{
    btns.forEach(x => x.setAttribute("aria-selected", x === b ? "true" : "false"));
    panes.forEach(p => p.hidden = p.dataset.day !== b.dataset.day);
  }}));
}}
</script>
"""
OUT.write_text(page, encoding="utf-8")
print(OUT)
