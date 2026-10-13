# ML Excessive Rainfall Outlook — first guess

A machine-learning **first-guess Excessive Rainfall Outlook (ERO)** for CONUS, Days 1–5, built to be looked at, put
down and tweaked by a forecaster — and to flag significant events **earlier than the issued outlook does**, with
confidence. Verified head-to-head against WPC's issued EROs on WPC's own verification (UFVS).

**Target (same as the ERO definition):** probability of flash flooding within 40 km (25 mi) of a point during the
12Z–12Z day, drawn at 5 / 15 / 25 / 40 / 55 / 70% (MRGL 5, SLGT 15, MDT 40, HIGH 70).

## The first guess (since 2026-10-13)

Two models with separate jobs, combined into one map:

| Part | Question it answers | What it is |
|---|---|---|
| **Model A** | How much of this area floods? (coverage → MRGL/SLGT/25%/MDT) | **v2.0** for Days 1–3 (GEFS + AI ensembles + HRRR time-lagged rates + flash flood guidance ratios + AIFS Single, logistic stack with calibration); **v1.2** for Days 4–5 |
| **Model B** | Is this a HIGH-type event? (severity) | Calibrated chance of Stage IV ≥ Atlas 14 100-yr rain within 100 km (LightGBM on GEFS 5-member features, trained on ~20 years: GEFSv12 reforecast 2002–2019 + operational 2021–2024) |

**HIGH is earned, not drawn by coverage alone:** a cell is HIGH only where Model B's severity clears an absolute bar
for that lead (anchored to how often WPC's own past HIGH areas got 100-yr rain), Model A is ≥ 40%, and the area has
≥ 3 connected cells. HIGH decisions are made at Days 1 and 3 (the Day 2 bar is not yet robust); other leads cap at MDT.
Isolated small areas (< 15 cells, never reaching 25%) are removed — they rarely verified. In the viewer, 25%/MDT areas that are **new this run** (not supported in the previous run within 100 km) are hatched.

Model A never uses WPC's outlooks as input; WPC is only the comparison.

## Results so far

**Early detection (event-level, 2025–26 out-of-sample, observed events = practically perfect UFVS fields):**

| | Our first guess | WPC issued |
|---|---|---|
| SLGT-level events caught at Day 1 / 3 / 5 | 79% / 67% / 42% | 45% / 25% / 8% |
| MDT-level events caught at Day 1 / 3 / 4 | 71% / 30% / 16% | 16% / 3% / 1% |
| False-alarm ratio, MDT areas (Days 2–3) | ~0.42 | ~0.2 |
| Weighted event CSI, Days 1–3 | **0.331** | 0.203 |

The trade-off is explicit: far earlier detection at a higher false-alarm rate. A run-to-run persistence filter was
tested and rejected (it halved early detection), so new-this-run areas are shown hatched instead of removed.

**Cell-level skill (fair categorical BSS, WPC given its best-case category probabilities):** v1.2 held-back
(Jul–Oct 2026) D1 .123, D2 .102, D3 .074; v2.0 fit-period Day 1 .118 → .145 over v1.2. Live scoring (final UFVS,
valid + 5 days) runs nightly; provisional looks are shown in the viewer before that.

**Shadow runs** (nightly, scored, behind the viewer toggle): v1.2L and v2.0L (LightGBM stacks — a pre-registered
comparison found +.004/+.005 BSS on Days 1–3), and the older v1.2-based first guess.

## Verification (how we know the numbers are right)

- **Truth:** WPC's Unified Flood Verification System (UFVS) — Stage IV > FFG, Stage IV > ARI, LSR flash flood and
  flood reports, USGS — 40 km neighbourhood, 12Z–12Z, with a frozen-precipitation mask. Final scores wait for the
  final posting (valid + 5 days); days WPC posts only under later-lead names are recovered from identical copies.
- **Audited** (VALIDATION.md section 24): WPC's printed coverages and BSS reproduced, timing peak at shift 0, an
  independent re-implementation agrees, and live, backtest and viewer pipelines are bit-consistent.
- **Pre-registration:** every experiment's pass rules are written in `VALIDATION.md` before it runs; results — passes
  and failures — are logged in `EXPERIMENTS.md`. New models run in **shadow** before any live use.

## Data

| Piece | Source |
|---|---|
| GEFS v12 (0.5°, 00Z, 31 members) | AWS `noaa-gefs-pds` (byte-range) |
| GEFSv12 reforecast 2002–2019 (5 members) | AWS `noaa-gefs-retrospective`, regridded to match NCEP's 0.5° product |
| AI ensembles (AIFS ENS, AIGEFS) and AIFS Single | ECMWF open data / dynamical.org history |
| HRRR (18Z D-1 + 00Z time-lagged, hourly APCP) | AWS `noaa-hrrr-bdp-pds` |
| Flash flood guidance | WPC 5-km FFG mosaic |
| 100-yr rainfall | NOAA Atlas 14 (6 h, 24 h) |
| Observed rainfall | Stage IV (IEM archive); MRMS for early first looks |
| Truth / comparison | WPC UFVS GeoJSON; WPC issued EROs |
| Archive for future work | HREF ensemble products, captured nightly (no public archive exists) |

## Running it

Windows Task Scheduler runs the pipeline nightly (laptop on and awake):

| Task | Local time | What |
|---|---|---|
| live archive | 3:15 am | all versions incl. first guess and shadows → `output/live/<init>/` |
| live scoring | 4:15 am | final-UFVS scores → `output/live/scores_v2.csv`, viewer rebuild |
| HREF capture | 4:45 am | HREF probability products → `data/processed/href/` |
| viewer refresh | 6:30 pm | provisional verification after WPC's ~21Z posting |

Viewer: `output/viewer/index.html` (first guess on top, observed, the Model B severity behind each HIGH decision;
everything else behind "show other versions"). Key scripts: `scripts/live_archive.py`, `scripts/live_v12.py`,
`scripts/live_v20.py`, `scripts/live_modelb.py`, `scripts/score_live.py`, `scripts/viewer.py`,
`scripts/early_detect.py` (event scorecard), `scripts/fit_modelb3.py` (Model B).

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m scripts.live_archive            # one night's run (normally scheduled)
.venv\Scripts\python -m scripts.viewer                  # rebuild the viewer
```

## Repository layout

`ero/` core library (grids, data ingest, verification) · `scripts/` training, live, scoring, viewer ·
`VALIDATION.md` pre-registered rules and outcomes · `EXPERIMENTS.md` every result · `HANDOFF.md` current state.
`data/`, `models/` and `output/` are local only (not in the repository).

## Next

1. **Evaluation checkpoints** (~Oct 26, ~Nov 9): live event scores decide the first-guess base and the LightGBM shadows.
2. **v2.1:** midday updates (12Z/18Z HRRR, observed rain so far) and hi-res input for Day 2 — also the path to a
   robust Day 2 HIGH bar.
3. **Storm motion and instability inputs** where 24-h totals mislead (progressive, low-instability systems).
4. Before sharing: score on WPC's ~10 km verification grid and compare with CSU-MLP.
