"""ERO category edges in one place, with an optional Enhanced band (prepared 2026-12-13 for WPC's Enhanced category,
launching 2027-04-05; no numeric definition published yet).

Category codes never change: 0 none, 1 MRGL, 2 SLGT, 3 MDT, 4 HIGH, so every ">= 3 is MDT+" comparison in the code
stays valid. Enhanced is a sub-band of SLGT, [ENH_LOW, MDT edge), reported as a separate mask, never as a new code.

ENH_LOW = None means Enhanced is off and every output is unchanged. To enable it, set ENH_LOW here (provisionally about
.25, the old 25% contour) once WPC publishes the definition. The environment variable ERO_ENH_LOW overrides it, for
testing only.
"""
import os

import numpy as np

EDGES = (0.05, 0.15, 0.40, 0.70)                 # MRGL, SLGT, MDT, HIGH lower edges
NAMES = ("none", "MRGL", "SLGT", "MDT", "HIGH")
LEVELS = {"MRGL": 1, "SLGT": 2, "MDT": 3, "HIGH": 4}
THRESHOLDS = dict(zip(("MRGL", "SLGT", "MDT", "HIGH"), EDGES))
ENH_LOW = None                                   # provisional Enhanced lower edge; None = off


def enh_low():
    """The Enhanced lower edge in force (ERO_ENH_LOW overrides ENH_LOW), or None when Enhanced is off."""
    v = os.environ.get("ERO_ENH_LOW")
    lo = float(v) if v not in (None, "") else ENH_LOW
    if lo is not None and not EDGES[1] < lo < EDGES[2]:
        raise ValueError(f"Enhanced lower edge {lo} must lie between SLGT ({EDGES[1]}) and MDT ({EDGES[2]})")
    return lo


def cat_of(p):
    """Category codes 0..4 of probabilities p (same as np.searchsorted(EDGES, p, side='right'))."""
    return np.searchsorted(EDGES, p, side="right")


def enh_mask(p):
    """Boolean mask of the Enhanced band [enh_low, MDT edge), or None when Enhanced is off."""
    lo = enh_low()
    if lo is None:
        return None
    p = np.nan_to_num(np.asarray(p, float), nan=0.0)
    return (p >= lo) & (p < EDGES[2])


def line_levels():
    """Category line levels for maps: the ERO edges, plus the Enhanced edge when it is on."""
    lo = enh_low()
    return EDGES if lo is None else tuple(sorted(EDGES + (lo,)))
