"""East outside the Northeast, Oct-May, Day 3 Moderates placed with a long record (VALIDATION.md 281; forecaster OK 2026-12-24).
Runs inside the East step, after scripts/east_cool.py. A box that our map has at Moderate (.40 to .70) before the East step stays one where the mean of two
standardised log-odds is at or above one bar: our own value, and the chance of a PP Moderate from a ridge logistic model trained on GEFS reforecasts and PP,
valid 2007-2019 (GEFS rain, rarity, extent, CAPE, moisture, IVT, upslope, recent rain, place, month). Below the bar it is shown at .39 and hatched. The bar
gives as many Moderate boxes as the 187 / 189 rules did over winters 2021-2026. It replaces 187 / 189 there; the Northeast, Highs, Days 4-5, Slights and
Marginals are not touched. What 187 / 189 alone would have drawn is kept as pre_el in day3_impactov.npz, for the comparison on new storms.
Missing inputs or any failure -> the 187 / 189 map. Rollback: ENABLED = False. Fit: python -m scripts.s281_east_long package."""
from pathlib import Path

import numpy as np

from scripts import west_area as WA
from scripts.impact_overlay import COOL

ENABLED = True
START = "20261225"           # first 00Z run with this step; a redo of an older run stays without it
FIT = Path(__file__).with_name("east_long.npz")
E6, LOW, NOT_NE = 1e-6, -9.0, ("Pacific", "WEST other", "", "NE")


def applies(init, day, valid):
    return ENABLED and str(init) >= START and day == 3 and valid // 100 % 100 in COOL


def chance(day, valid, S5, I, wet, F):
    """Log-odds of a PP Moderate from the long record on the whole grid; LOW where little or no rain is forecast or outside the area."""
    from ero import grid
    X, _ = WA.features(day, valid, S5, I, wet, F)
    w = F["area"].ravel() > 0
    la, lo, s = grid.LAT2D.ravel()[w], grid.LON2D.ravel()[w], 2 * np.pi * (valid // 100 % 100) / 12
    Z = np.column_stack([WA.TR.get(n, lambda x: x)(X[:, j].astype(float)) for j, n in enumerate(WA.NAMES)]
                        + [la, lo, la ** 2 / 100, lo ** 2 / 100, la * lo / 100, np.full(la.size, np.sin(s)), np.full(la.size, np.cos(s))])
    o = np.nan_to_num((Z - F["mean"]) / F["sd"]) @ F["coef"] + float(F["intercept"])
    out = np.full(w.size, LOW)
    out[w] = np.where(X[:, 1] >= .5, np.maximum(o, LOW), LOW)
    return out.reshape(F["area"].shape)


def place(before, lr, F):
    """(Moderate boxes of the map before the East step in the area, those that stay)."""
    q = np.nan_to_num(np.asarray(before, float))
    c = (F["area"] > 0) & (q >= .40 - E6) & (q < .70 - E6)
    v = np.log(np.clip(q, .001, .95) / (1 - np.clip(q, .001, .95)))
    am, asd, bm, bsd, bar = F["scale"]
    return c, c & ((v - am) / asd / 2 + (lr - bm) / bsd / 2 >= bar)


def step(init, day, valid, g, before, hatch, inputs=None):
    """(new grid, hatch mask, meta record). g = the map after 187 / 189, before = the map ahead of them."""
    with np.load(FIT) as z:
        F = {k: z[k] for k in z.files}
    q = np.nan_to_num(np.asarray(before, float))
    if not ((F["area"] > 0) & (q >= .40 - E6)).any():
        return g, hatch, {"moderates_before": 0}
    S5, I, wet = inputs or WA.load_inputs(init)
    lr = chance(day, valid, S5, I, wet, F)
    c, keep = place(before, lr, F)
    new = np.where(c, np.where(keep, before, .39), g).astype(np.asarray(g).dtype)
    old = c & (np.nan_to_num(np.asarray(g, float)) >= .40 - E6)
    return new, np.where(c, ~keep, hatch), {"moderates_before": int(c.sum()), "old_rule": int(old.sum()), "now": int(keep.sum()), "in_both": int((keep & old).sum()), "recent_rain": wet is not None,
                                            "chance_max": round(float(1 / (1 + np.exp(-lr[c].max()))), 3) if c.any() else None}
