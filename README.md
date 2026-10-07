# ML Excessive Rainfall Outlook

A machine-learning Day 1–3 Excessive Rainfall Outlook (ERO) for CONUS, trained on GEFSv12 and verified
head-to-head against WPC's issued EROs.

**Target (same as the ERO definition):** probability of flash flooding within 40 km (25 mi) of a point
during the 12Z–12Z day, contoured at MRGL 5% / SLGT 15% / MDT 40% / HIGH 70%.

## Data

| Piece | Source | Notes |
|---|---|---|
| Predictors | GEFSv12 0.5° on AWS (`noaa-gefs-pds`), 00Z cycles, f18–f84 | Byte-range download of ~15 fields + all 31 members' QPF. ~7 s, 2.6 MB per cycle |
| Labels | NCEI Storm Events, flash flood events | Begin/end points → 40-km neighborhood per ERO day |
| Baseline | WPC issued EROs via the IEM archive | 08Z issuance (sees the same 00Z guidance) rasterized to the grid |

## How it tries to beat CSU-MLP

1. **Member-level QPF probabilities**, including *neighborhood* exceedance (P of any member putting 1/2/3"
   within ~50/100/150 km) and 6-h rate exceedance, not just mean/point QPF.
2. **Moisture-transport dynamics:** 850-hPa moisture flux magnitude, components, and convergence.
3. **Antecedent soil moisture** at the start of the window.
4. **Terrain:** elevation, roughness, and slope.
5. **PWAT standardized anomaly** against a per-gridpoint monthly climatology.
6. **An honest benchmark:** out-of-fold scores (2-week blocked CV) compared against WPC's actual outlooks on
   identical days and points, with WPC's categories given their best possible (recalibrated) probabilities.

## Run

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
powershell -ExecutionPolicy Bypass -File run_all.ps1     # full pipeline
.venv\Scripts\python -m ero forecast                      # today's Day 1-3 outlook -> output/
.venv\Scripts\python -m ero case --init 2023-07-10        # hindcast vs WPC + reports
```

Outputs: `output/verification.md`, `output/reliability.png`, `output/feature_importance.csv`, maps in `output/`.

## Roadmap (next gains, roughly in order of expected value)

- **Better labels:** add Stage IV / MRMS QPE exceeding ARI and flash flood guidance (like WPC's UFVS) to
  cut the population bias in reports.
- **Observed antecedent rainfall:** 1/3/7-day Stage IV totals before the window, plus impervious-surface and burn-scar layers.
- **Higher-resolution / convection-allowing input** for Day 1 (HRRR, REFS) to capture rain rates.
- **Spatial models** (U-Net on whole maps) to learn feature patterns rather than per-point stats.
- **More training years** from the GEFSv12 reforecast (2000–2019).
