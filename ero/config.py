"""Project-wide settings: paths, domain, lead-time windows, ERO definitions."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"              # Storm Events CSVs, WPC ERO shapefile zips
GEFS_CACHE = DATA / "gefs"      # one compressed .npz of CONUS-cropped fields per GEFS cycle
PROCESSED = DATA / "processed"  # label grids, WPC grids, training table, OOF predictions
MODELS = ROOT / "models"
import os as _os0
OUTPUT = Path(_os0.environ["ERO_OUTPUT_DIR"]) if _os0.environ.get("ERO_OUTPUT_DIR") else ROOT / "output"  # early run: scratch copy

for _p in (RAW, GEFS_CACHE, PROCESSED, MODELS, OUTPUT):
    _p.mkdir(parents=True, exist_ok=True)

# CONUS domain on the native GEFS 0.5-degree grid
LAT_MIN, LAT_MAX = 24.0, 50.0
LON_MIN, LON_MAX = -125.0, -66.0
RES = 0.5

# ERO days are 12Z-12Z. From a 00Z GEFS cycle, Day N covers f(12+24(N-1)) .. f(36+24(N-1)).
import os as _os
LEAD_DAYS = tuple(int(x) for x in _os.environ.get("ERO_LEAD_DAYS", "1,2,3").split(","))
# internal truth for labels and internal scores (VALIDATION.md section 36): ufvs_v2_masked (official masked UFVS) or
# ufvs_v2w_masked (cool-season West without ST4 > ARI-only hits)
TRUTH = _os.environ.get("ERO_TRUTH", "ufvs_v2_masked")
FHRS = list(range(18, 85, 6))  # ends of the 6-h buckets needed for Days 1-3


def day_fhrs(day: int) -> list[int]:
    """Forecast hours (6-h bucket ends) inside ERO Day `day` for a 00Z cycle."""
    start = 12 + 24 * (int(day) - 1)  # int(): numpy int8 lead days would overflow past 127 h
    return [start + 6, start + 12, start + 18, start + 24]


# ERO definition: probability of rainfall exceeding flash flood guidance within 25 mi (40 km) of a point
NEIGHBOR_KM = 40.0
ERO_LEVELS = {"MRGL": 1, "SLGT": 2, "MDT": 3, "HIGH": 4}
ERO_THRESHOLDS = {"MRGL": 0.05, "SLGT": 0.15, "MDT": 0.40, "HIGH": 0.70}

# WPC issuance cycle compared against our 00Z GEFS forecast (the ~08Z Day 1-3 package)
WPC_CYCLE = 8

N_MEMBERS = 31

# Training period. Everything after TRAIN_END (2026 onward) is a holdout: never used for training, tuning,
# label calibration or climatologies.
import datetime as _dt
TRAIN_START = _dt.date(2021, 1, 1)
TRAIN_END = _dt.date(2025, 12, 31)
