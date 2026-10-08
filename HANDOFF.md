# Handoff: state of the ML ERO project (written 2026-10-07 evening)

For a new Claude Code session (e.g. on the home PC): read this, README.md, VALIDATION.md and EXPERIMENTS.md first.

## Rules from the user (non-negotiable)
- Never delete anything without the user's explicit OK (rename/move aside instead); don't fill the disk (stop below
  ~150 GB free). Nothing goes online except code/docs pushed to the user's PRIVATE backup repo
  https://github.com/mseovino/ml-ero-outlook (approved 2026-10-08; data/models/output stay local).
- Disk: user authorized (2026-10-08) deleting superseded, regenerable data if free space nears 100 GB (act at
  120 GB): v3_ante tables, dataset.parquet, then tables replaced by an adopted retrain. Log each deletion here.
- Check every long job (watchdogs in `scripts/watchdog.py`, monitors); never let a failure sit unnoticed.
- Verification must be provably correct before any claim. Pre-register rules before experiments (VALIDATION.md §10).

## Current model
- **v1.0** (git tag) = 50/50 blend of v2 (31-member GEFS features) and v3 (GEFS control + 5 members, Stage IV
  labels), Days 1-3. 2025 forward test and 2026 holdout both beat WPC (VALIDATION.md §5, §8, §9).
- **Days 4-5**: Days 1-5 retrain (`data/processed/v3_d15`, `v2_forward_d15`) beats WPC Day 4-5 (0.049 vs 0.021,
  0.032 vs 0.008 BSS, 2025); slightly worse than v1.0 at Days 1-3, so use it for Days 4-5 only. Not yet in the live
  archive.

- **v1.1 (experimental)** = v1.0 + AIFS ENS + AIGEFS logistic stacking with isotonic calibration (`ero/stack.py`,
  `models/stack_v11.json`, rules VALIDATION.md §12). Archived daily next to v1.0 from the 2026-10-08 run; judged
  prospectively (>= 60 scored live days, `output/live/scores_v2.csv`). Scheduled tasks now run 03:15 (archive) and
  04:15 (scoring) local so AIGEFS (~06:50Z) is complete.

- **v1.2 (experimental, live from the 2026-10-09 3:15 am run)** = forward-model base + AIFS ENS/AIGEFS + GEFS member
  agreement + precip-type add-on, Days 1-5 (`scripts/live_v12.py`, `models/stack_v12.json`, VALIDATION.md section 17).
  Switched on by the file `models/ENABLE_V12`; delete/rename it to switch off.

## Verification truth (important)
- UFVS from WPC GeoJSON: `data/processed/ufvs_v2_masked.npz` = all layers with frozen-precip mask (primary since §11); `ufvs_v2.npz` = all layers unmasked, `ufvs_ffg.npz` = ST4>FFG only (what WPC's
  daily images print), `ufvs.npz` = old buggy build (kept for reference). Env `ERO_UFVS_PATH` selects one.
- Validated: we reproduce WPC's bulk Marginal/Slight coverage within ~0.3 pts under both definitions
  (`scripts/check_bulk_fc.py`). Moderate/High do not match yet because **63 days are missing from WPC's public
  GeoJSON** (incl. 19 of 51 Day-1 MDT+ days in the last year); list in `output/ufvs_missing_dates.csv`. The user is
  asking WPC's verification team for them. Fallback: rebuild UFVS from IEM LSRs + Stage IV/FFG + ARI.
- Frozen precipitation: `ero/ptype.py` builds per-day MRMS frozen fraction (PrecipFlag snow + typed precip at surface
  temp <= 0 C, weighted by MRMS Pass2 QPE), 0.1-degree boxes, 2021+. Next: mask cells that fell mostly frozen out of
  truth and labels, re-score everything (ML, WPC, CSU) and report the mask's effect separately.

## Running / pending jobs (all resumable: they skip finished files)
| Job | Command | Log |
|---|---|---|
| MRMS precip type 2024-06-15..2026-10-06, then 2021-01-01..2024-06-14 | `ptype.download_range(start, end, workers=10)` | data/ptype_download2.log |
| ECMWF IFS ENS exceedance probs (Google mirror; pre-Feb-2024 0.4-deg from AWS) | `python -m ero download-ai --model ifsens_ep ...` | data/ai4_ifsens_ep_*.log |
| Forecast-antecedent experiment (v3 with `ERO_FC_ANTE=1`, tag `_ante`) | `ERO_FC_ANTE=1 ERO_V3_TAG=_ante python -m scripts.run_v3 --from tables` | data/run_ante.log |
`resume_all.ps1` restarts the downloads and watchdogs. Done: AIGEFS 484/490 (6 not published), AIFS ENS 460/463.

## Next steps (agreed order)
1. Score the antecedent experiment: `python -m scripts.eval_ante` (applies VALIDATION.md §10 rules; writes
   output/ante_eval/). Show the 10 worst-hurt days as maps for the user before adopting anything.
2. Frozen mask on truth + labels (2021+ from MRMS; earlier training years need a model-based phase proxy, validated
   against MRMS on 2021+). Add a West snow-level feature (freezing level minus terrain; `features3` already computes
   an approximate freezing level `fz` and `elev`).
3. Underdispersion check (reliability split by GEFS spread).
4. AI/EPS stacking on top of the blend (AIGEFS members `data/ai/aigefs_*.npz`; AIFS/IFS ENS 24-h exceedance
   probabilities `data/ai/*_ep_*.npz`, layout prob[threshold(1,5,10,20,25,50,100 mm), day 1-5, NY, NX]).
5. NHC track/intensity features.
6. Rebuild the scorecard (`scripts/report_data.py`, `scripts/build_report.py`) with corrected truth and Days 4-5;
   republish the artifact (https://claude.ai/artifact/LrDWCbkdWu584uZqGZeV66).

## Gotchas learned the hard way
- ECMWF `.index` files before ~mid-2026 are several sub-indexes concatenated (offsets restart at 0): `aiens.download_ep`
  shifts each segment. The AWS bucket throttles ("SlowDown"); the Google mirror doesn't.
- NOAA AIGEFS `.idx` offsets are wrong for 2026-04-01..16: `aiens._scan_for_apcp` walks the GRIB headers instead.
- PowerShell `*>` writes UTF-16 logs; the watchdog decodes them.
- Write files with `encoding="utf-8"` (Windows cp1252 default breaks on symbols).
- Scheduled tasks "ML ERO live archive" (02:30) and "ML ERO live scoring" (03:30) run on the laptop; re-create them on
  a new machine (`scripts/live_archive.py`, `scripts/score_live.py`).
