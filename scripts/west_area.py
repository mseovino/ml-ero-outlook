"""West Coast by area, Oct-May, Days 1-3 (VALIDATION.md 251). Runs after scripts/west_cool.py and before the REFS step.
  1. Moderates in seven areas: the calibrated value is averaged with a long-record model of that area (GEFS rain, moisture transport, instability, rarity,
     recent rain; PP Moderates 2007-2025), each standardised in the area; one bar per area (80% of last winter's number of Moderate cells).
     What is left of a Moderate outside the areas is dropped too when it is smaller than the live size rule allows.
  2. Oregon / Washington box: the 191 soil rule at .35 on dry ground, 1 on wet ground, on Slights and Marginals only.
  3. California Slights and Marginals: the same with the PP Slight and Marginal areas; a cell taken out of a Moderate stays at least Slight.
  4. Los Angeles / San Diego: a Moderate box where the long-record chance alone reaches 80% is shown as High (.70); a High there without it becomes a Moderate (.69).
  5. Oregon / Washington Slights (251g): a Slight whose value (ours averaged with the long-record chance of a PP Slight) is below the bar becomes a Marginal (.149);
     the bar keeps 80% of last winter's Slight cells. Nothing is added; Moderates and Marginals stay. Fit: scripts/s251g_river.py fit_live.
  6. Northern California (Bay Area + rest of N California), Day 3 only: fewer than NORTH_MIN Moderate boxes in the region become Slights (294); off: NORTH_MIN = 0.
Missing inputs -> that day unchanged. Values before the step are kept as pre_wa. Rollback: ENABLED = False. Fit: scripts/s251_package.py fit."""
import datetime as dt
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from scripts.impact_overlay import COOL, _small, day_rules, keep_corroborated, mdt_remap, rules

ENABLED = True       # on since 2026-12-24, forecaster OK (VALIDATION 251d)
MODERATES, LA_HIGH, SOIL, CALIFORNIA = True, True, False, False      # the parts, once ENABLED; SOIL and CALIFORNIA failed or were a trade-off (251)
OW_SLIGHTS = True    # on since 2026-12-24, forecaster OK (VALIDATION 251g); False takes away only this part
NORTH_MIN = 8        # on since 2026-12-25, forecaster OK (VALIDATION 294); Day 3 only, 0 takes away only this part
HIGH_LINE = .80      # long-record chance of a PP Moderate in the Los Angeles / San Diego area that turns a Moderate box into a High
K_DRY = .35
FIT = Path(__file__).with_name("west_area.npz")
E6, G0, DP = 1e-6, 9.80665, {"850": 22500.0, "700": 17500.0, "500": 20000.0}
NAMES = ["mean24", "nb_mean", "nb5_mean", "p50_6", "p100_24", "rmax6", "rmax24", "pct_mean", "extent", "cape", "pwat", "llj", "mflux", "speed", "ivt", "ivt_nb3",
         "ivt_dur", "upslope", "wet30", "wet3"]
_lg = lambda x: np.log(np.maximum(x, .02))
_l1 = lambda x: np.log1p(np.maximum(x, 0))
TR = {**{n: _lg for n in ("mean24", "nb_mean", "nb5_mean", "p100_24")}, **{n: _l1 for n in ("p50_6", "rmax6", "rmax24", "extent", "wet30", "wet3", "cape", "upslope")},
      "pct_mean": lambda x: -np.log(np.maximum(1 - x, .003)), "ivt": lambda x: np.maximum(x, 0) / 250, "ivt_nb3": lambda x: np.maximum(x, 0) / 250}
lgt = lambda p: np.log(np.clip(p, .005, .99) / (1 - np.clip(p, .005, .99)))


def applies(day, valid):
    return ENABLED and day in (1, 2, 3) and valid // 100 % 100 in COOL


def size(x, live, day, model, aifs):
    """The live size rule for Moderates (.40 to .69) on a changed map, with its exceptions: AIFS 2 inches or more, or a small area that is on the live map."""
    r = model["rules"]
    n, buf = day_rules(model, day)[1], r["buf_km"]
    back = keep_corroborated(np.nan_to_num(_small(x, .40, .70, .399, n, buf)), x, aifs, r["K"]["q_in"], n, buf)
    small = (live >= .40 - E6) & (np.nan_to_num(_small(live, .40, .70, .399, n, buf)) < .40 - E6)
    return np.where(small & (x >= .40 - E6), x, back)


def scores(g, cal, L, bars, area):
    """Score minus bar per level (Marginal, Slight, Moderate); -inf where the rule has no value (almost no rain forecast, or outside the areas)."""
    c, S = lgt(np.nan_to_num(np.asarray(cal, float))), np.full((3, *g.shape), -np.inf)
    L = L.reshape(S.shape)
    for l in range(3):
        for k in range(1, 8):
            m = (area == k) & np.isfinite(L[l])
            a, b, p, q, bar = bars[l, k - 1]
            S[l][m] = ((c[m] - a) / b + (L[l][m] - p) / q) / 2 - bar
    return S


def moderates(g, S, area, day, model, aifs):
    """Step 1: Moderates redrawn per area; a cell taken out becomes .399 (Slight), a new one needs at least a Slight."""
    f0, w = np.nan_to_num(np.asarray(g, float)), area > 0
    x = f0.copy()
    x[w & (f0 >= .40 - E6) & (f0 < .70)] = .399
    up = w & (S[2] >= 0) & (f0 >= .15 - E6)
    x[up] = np.maximum(f0[up], .40)
    x = size(x, f0, day, model, aifs)
    return np.where((x < .40 - E6) & (f0 < .40 - E6), f0, x)      # a new Moderate that is too small goes back to its value before


def la_high(g, L3, area):
    """Los Angeles / San Diego: a Moderate box with a long-record chance of HIGH_LINE or more is High; a High box without it is a Moderate (.69)."""
    c = 1 / (1 + np.exp(-np.nan_to_num(L3.reshape(g.shape), nan=-20.)))
    x = np.where((area == 1) & (g >= .70 - E6), .69, g)
    return np.where((area == 1) & (g >= .40 - E6) & (c >= HIGH_LINE), np.maximum(g, .701), x)      # .701: exactly .70 is below the High line once stored as float32


def small_north(g, area, day, least=None):
    """Step 6: (map, boxes changed). Day 3: fewer than `least` Moderate boxes in the Bay Area + rest of N California together become .399 (Slight); left alone when
    there is a High in the region."""
    least = NORTH_MIN if least is None else least
    v, w = np.nan_to_num(np.asarray(g, float)), (area == 2) | (area == 3)
    m = w & (v >= .40 - E6)
    if day != 3 or not 0 < m.sum() < least or (v[w] >= .70 - E6).any():
        return g, 0
    return np.where(m, .399, g), int(m.sum())


def soil_step(g, cut):
    """Step 2: Oregon / Washington Slights and Marginals lowered to the soil-rule map (cut); a Moderate is never touched."""
    return g if cut is None else np.where(g < .40 - E6, np.minimum(g, np.nan_to_num(cut)), g)


def california(g, was, S, area, L0):
    """Step 3: California Slights and Marginals redrawn; Moderates stay, and a former Moderate (was) stays at least Slight."""
    ca, mod = (area >= 1) & (area <= 5) & np.isfinite(L0), g >= .40 - E6
    sl = mod | was | (S[1] >= 0)
    mg = sl | (S[0] >= 0)
    y = np.where(sl, np.where(mod, g, np.clip(g, .15, .399)), np.minimum(g, .149))
    y = np.where(mg, np.maximum(y, .05), np.minimum(y, .049))
    return np.where(ca, y, g)


def percentile(m, day, valid, F):
    """Model-climate percentile of the GEFS mean 24-h rain (as scripts/s137_highsep.pct) on the cells of F["near"]; 0 elsewhere."""
    doy, c, ql = dt.datetime.strptime(str(valid), "%Y%m%d").timetuple().tm_yday, F["centres"], F["ql"]
    dist = np.minimum(np.abs(c - doy), 366 - np.abs(c - doy))
    Q, x = F[f"clim_{day}"][int(np.argmin(dist))], np.nan_to_num(m).ravel()[F["near"]]
    k, j = np.clip((x[None] >= Q).sum(0) - 1, 0, len(ql) - 2), np.arange(x.size)
    q0, q1 = Q[k, j], Q[k + 1, j]
    f = np.where(q1 > q0, (x - q0) / np.maximum(q1 - q0, 1e-9), 0)
    p = ql[k] + np.clip(f, 0, 1) * (ql[k + 1] - ql[k])
    out = np.zeros(m.size)
    out[F["near"]] = np.where(x >= Q[-1], 1.0, np.where(x <= Q[0], 0.0, p))
    return out.reshape(m.shape)


def recent_rain(init, path):
    """(3-day, 30-day) rain in inches per cell from the daily Stage IV archive (read only), last day = init - 2; NaN when the archive is behind."""
    with np.load(path) as z:
        ds, q = z["dates"].astype(int), z["q"]
    d0 = dt.datetime.strptime(str(init), "%Y%m%d")
    day = lambda k: int(f"{d0 - dt.timedelta(k):%Y%m%d}")
    at = {int(x): j for j, x in enumerate(ds)}
    from ero import grid
    land = grid.land_mask().ravel()
    get = lambda ks: [q[at[day(k)]].astype(np.float32) for k in ks if day(k) in at]
    m30 = [a for a in get(range(2, 32)) if np.isfinite(a[land]).mean() > .5]
    if day(2) > ds.max() or len(m30) < 25:
        return None
    s = lambda ks: sum(np.nan_to_num(a) for a in get(ks)) / 25.4
    return s(range(2, 5)), s(range(2, 32))


def features(day, valid, S5, I, wet, F):
    """(area cells x NAMES, usable cells): the inputs of the long-record models for one lead day. S5 = data/processed/sev5_inputs of the run, I = control-member
    fields (scripts/opgefs_ingr_pull.py: fields, names)."""
    from ero import grid
    land, area = grid.land_mask(), F["area"]
    w = area.ravel() > 0
    g = lambda n: np.nan_to_num(S5[f"{day}_g5_{n}"].astype(float))
    m, nx = g("mean24_in"), [str(n) for n in I["names"]]
    A = np.asarray(I["fields"]).astype(np.float32)
    t0, t1 = 2 * (day - 1), 2 * (day - 1) + 1
    f = lambda n: A[nx.index(n)]
    cape, pwat, llj, mfl, spd = [], [], [], [], []
    for t in (t0, t1):
        j = np.hypot(f("u850")[t], f("v850")[t])
        mu, mv = (sum(f(f"{c}{l}")[t] for l in ("850", "700", "500", "300")) / 4 for c in "uv")
        cape.append(f("cape")[t]); pwat.append(f("pwat")[t]); llj.append(j); mfl.append(f("q850")[t] * j); spd.append(np.hypot(mu, mv))
    z = lambda n: np.nan_to_num(f(n).astype(float))
    iu, iv = (sum(z(f"q{l}") * z(f"{c}{l}") * dp for l, dp in DP.items()) / G0 for c in "uv")
    mag = np.hypot(iu, iv)
    win = [t for t in (t0 - 1, t0, t1, t1 + 1) if 0 <= t < mag.shape[0]]
    up = np.maximum(iu.reshape(len(iu), -1)[:, w] * F["dzde"] + iv.reshape(len(iv), -1)[:, w] * F["dzdn"], 0.) * 1000.
    top = mag[[t0, t1]].max(0)
    pc = percentile(m, day, valid, F)
    C = {"mean24": m, "nb_mean": ndi.maximum_filter(m, 3), "nb5_mean": ndi.maximum_filter(m, 5), "p50_6": g("p50_6"), "p100_24": g("p100_24"), "rmax6": g("rmax6"),
         "rmax24": g("rmax24"), "pct_mean": pc, "extent": ndi.uniform_filter(((pc >= .97) & land).astype(float), 9, mode="constant") * 81,
         "cape": np.stack(cape).max(0), "pwat": np.stack(pwat).max(0), "llj": np.stack(llj).max(0), "mflux": np.stack(mfl).max(0), "speed": np.stack(spd).mean(0),
         "ivt": top, "ivt_nb3": ndi.maximum_filter(top, 3), "ivt_dur": (np.stack([ndi.maximum_filter(mag[t], 3) for t in win]) >= 250).sum(0).astype(float)}
    nan = np.full(m.size, np.nan)
    C["wet3"], C["wet30"] = wet if wet is not None else (nan, nan)
    X = np.column_stack([up[[t0, t1]].max(0) if n == "upslope" else np.asarray(C[n], float).ravel()[w] for n in NAMES]).astype(np.float32)
    ok, need = X[:, 1] >= .25, [j for j, n in enumerate(NAMES) if not n.startswith("wet")]
    if ok.any() and not np.isfinite(X[ok][:, need]).all() or not (X[:, NAMES.index("pwat")] > 0).any():
        raise ValueError("missing values in the rain or control-member fields")
    return X, ok


def long_record(day, X, ok, F):
    """(3 x cells of the whole grid) log-odds of PP Marginal, Slight, Moderate from the long record: mean of the models with and without the recent rain."""
    area = F["area"].ravel()
    ar, L = area[area > 0], np.full((3, area.size), np.nan)
    Z = np.column_stack([TR.get(n, lambda x: x)(X[:, j].astype(float)) for j, n in enumerate(NAMES)])
    for l in (1, 2, 3):
        o = np.zeros(len(ar))
        for k in range(1, 8):
            m = ar == k
            for h, cols in enumerate((np.arange(len(NAMES)), np.array([j for j, n in enumerate(NAMES) if not n.startswith("wet")]))):
                p, c = F[f"{day}_{l}_{k}_{h}"], len(cols)
                o[m] += (np.nan_to_num((Z[m][:, cols] - p[:c]) / p[c:2 * c]) @ p[2 * c:3 * c] + p[-1]) / 2
        L[l - 1, area > 0] = np.where(ok, o, np.nan)
    return L


def ow_slights(g, cal, day, X, ok, F):
    """Step 5: (map, cells changed). Oregon / Washington Slights below the bar become Marginals."""
    area = F["area"].ravel()
    ar = area[area > 0]
    Z = np.column_stack([TR.get(n, lambda x: x)(X[:, j].astype(float)) for j, n in enumerate(NAMES)])
    own = [c for k in range(1, 8) for c in ((ar == k).astype(float), (ar == k) * Z[:, 1])]
    L = np.zeros(len(ar))
    for h, cols in enumerate((np.arange(len(NAMES)), np.array([j for j, n in enumerate(NAMES) if not n.startswith("wet")]))):
        z, p = np.column_stack([Z[:, cols], *own]), F[f"ow_{day}_{h}"]
        c = z.shape[1]
        L += (np.nan_to_num((z - p[:c]) / p[c:2 * c]) @ p[2 * c:3 * c] + p[-1]) / 2
    a, b, m, q, bar = F[f"ow_bar_{day}"]
    x = np.asarray(g, float).copy()
    v = x.ravel()[area > 0]
    s = ((lgt(np.nan_to_num(np.asarray(cal, float))).ravel()[area > 0] - a) / b + (L - m) / q) / 2
    cut = (ar >= 6) & ok & (v >= .15 - E6) & (v < .40 - E6) & (s < bar)
    x.flat[np.flatnonzero(area > 0)[cut]] = .149
    return x, int(cut.sum())


def load_inputs(init):
    """GEFS member rain (made by the nightly run), control-member fields (kept file or a direct fetch of about 60 small pieces), recent rain (optional)."""
    from ero import config as C
    from scripts.opgefs_ingr_pull import one, path
    d0 = dt.datetime.strptime(str(init), "%Y%m%d").date()
    if not path(d0).exists():
        path(d0).parent.mkdir(parents=True, exist_ok=True)
        r = one(d0, min_free=1.0)
        if not path(d0).exists():
            raise RuntimeError(f"control-member fields: {r[1]}")
    with np.load(C.PROCESSED / "sev5_inputs" / f"{init}.npz") as z:
        S5 = {k: z[k] for k in z.files}
    with np.load(path(d0)) as z:
        I = {k: z[k] for k in z.files}
    try:
        wet = recent_rain(init, C.PROCESSED / "st4_cell_daily.npz")
    except Exception as e:
        print(f"west_area: recent rain not read ({str(e)[:80]})")
        wet = None
    return S5, I, wet


def step(init, sh, cal, raw, valid, model, aifs=None, inputs=None, parts=None):
    """(final grids, grids before the step, meta record). Any failure -> that day unchanged."""
    sh, before, rec = dict(sh), {}, {}
    mod, soil, cal_s, high, ow, north = (*parts, False, False)[:6] if parts else (MODERATES, SOIL, CALIFORNIA, LA_HIGH, OW_SLIGHTS, NORTH_MIN > 0)
    days = [d for d in sorted(sh) if (applies(d, valid[d]) if parts is None else d in (1, 2, 3) and valid[d] // 100 % 100 in COOL)]
    if not days:
        return sh, before, rec
    with np.load(FIT) as z:
        F = {k: z[k] for k in z.files}
    S5, I, wet = inputs or load_inputs(init)
    rec["recent_rain"] = wet is not None
    area = F["area"]
    n = lambda g, t: [int(((np.nan_to_num(g) >= t - E6) & (area == k)).sum()) for k in range(1, 8)]
    for d in days:
        g0 = sh[d]
        r = {"mdt_before": n(g0, .40), "slgt_before": n(g0, .15), "mrgl_before": n(g0, .05)}
        try:
            X, ok = features(d, valid[d], S5, I, wet, F)
            L = long_record(d, X, ok, F)
            S = scores(np.nan_to_num(g0), cal[d], L, F[f"bars_{d}_0"], area)
            g = np.nan_to_num(np.asarray(g0, float))
            was = (g >= .40 - E6) & (area > 0)
            if mod:
                g = moderates(g, S, area, d, model, (aifs or {}).get(d))
            if soil:
                g = soil_step(g, soil_cut(init, d, g0, cal[d], raw[d], model))
            if cal_s:
                g = california(g, was, S, area, L[0].reshape(g.shape))
            if high:
                g = la_high(g, L[2], area)
            if north:
                g, r["north_small_cut"] = small_north(g, area, d)
            if ow:
                g, r["ow_slights_cut"] = ow_slights(g, cal[d], d, X, ok, F)
            r["high_added"] = int(((g >= .70 - E6) & (np.nan_to_num(np.asarray(g0, float)) < .70 - E6)).sum())
            new = np.where(np.isfinite(np.asarray(g0, float)), g, g0).astype(np.asarray(g0).dtype)
            r.update(mdt_after=n(new, .40), slgt_after=n(new, .15), mrgl_after=n(new, .05),
                     chance=[round(float(1 / (1 + np.exp(-np.nanmax(L[2][area.ravel() == k])))), 3) if np.isfinite(L[2][area.ravel() == k]).any() else 0. for k in range(1, 8)])
            before[d], sh[d] = g0, new
        except Exception as e:
            r["error"] = str(e)[:150]
        rec[str(d)] = r
    return sh, before, rec


def soil_cut(init, day, g, cal, raw, model):
    """The 191 soil-rule map for Days 1-3 (dry ground K_DRY, wet ground 1), or None when the soil field is missing."""
    from scripts import west_cool as WC
    from scripts.east_cool import gate_inputs
    got = gate_inputs(init, [day])
    if day not in got:
        return None
    with np.load(WC.SOIL_Q70) as z:
        q70, box = z["q70"].astype(float), z["box"]
    s = got[day][1]
    k = np.where(box, np.where(s >= q70, 1., K_DRY), 1.)
    new = rules(mdt_remap(cal * k, day_rules(model, day)[0]), model, raw * k, None, day)
    return np.where(box & np.isfinite(s) & np.isfinite(q70) & (np.nan_to_num(new) < np.nan_to_num(g)), new, g)
