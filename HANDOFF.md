# Handoff: state of the ML ERO project (first written 2026-10-07; current state updated 2026-11-02)

For a new Claude Code session: read "Current state" below first, then DOCTRINE.md (decisions and their status),
VALIDATION.md (pre-registered tests and outcomes), AUDIT_CASES.md (live cases) and README.md. The sections after
"Current state" are dated history; where they disagree with it, "Current state" wins.

## Rules from the user (non-negotiable)
- Never delete anything without the user's explicit OK (rename/move aside instead).
- Disk: superseded, regenerable data may be deleted if free space falls below ~120 GB; never go below 100 GB. Log
  each deletion here.
- Online: only the PRIVATE repo https://github.com/mseovino/ml-ero-outlook (code/docs; models and rolling state as
  private release assets for the cloud run; Actions logs) and the PUBLIC map site
  https://mseovino.github.io/ml-ero-site/map/ (rendered products only, marked experimental, not an official NWS/WPC
  product). Never publish internal NWS/WPC graphics or chat screenshots the forecaster shares; NWS text (MPDs, ERDs,
  AFDs) is paraphrased, never redistributed, and never a model input.
- Downloads to the laptop need the user's explicit OK (state source and size). The laptop cannot install gh (org
  policy); do not work around it - everything goes through git branches (see "Cloud nightly pipeline").
- Nothing live changes without the user's OK. After a clear pass and rigorous double checks, deploy directly (no new
  shadow). Model A never sees WPC outlooks; category / severity judgment is Model B and doctrine.
- Check every job (monitors); never let a failure sit unnoticed. Failure-handling tests run on copies (the original
  Stage IV store was lost to a test on 2026-10-24).
- Verification must be provably correct before any claim. Pre-register rules before experiments (VALIDATION.md §10);
  compare all candidates under a pre-declared selection rule with seed checks. Record decisions in DOCTRINE.md (status
  table) separately from statistical records in VALIDATION.md, and name the truth in every verdict. Keep likelihood
  (probability) and consequence (impacts) separate.

## Current state (2026-11-02) - read this first
**00Z issued first guess (cloud, 07:05Z nightly + 07:45Z retry; unchanged by anything below):**
- Days 1-3: v2.0 HFA + urban stack (`models/V20_STACK` -> `stack_v20_hfa_u_2run.json`; sections 54, 56) -> low-rate
  maps (`models/lowrate_cal.json`; 36b R-east, 36c cool-season West) -> doctrine G-conv with the D2b ceiling
  (low-instability cells limited to Slight, min(p, 0.39); section 71; `models/doctrine_gate.json`) -> Model B HIGH
  gate -> small-area rule (`scripts/live_modelb.py`). Day 3 HIGH off since 2026-10-22.
- Days 4-5: E2 base (section 66; the previous day's 12Z EPS, falls back to v1.2), 0.14 low-instability cap.
- Dormant: the section 55b summer switch (`models/V20_SEASONAL.json`) activates 2027-06-01; before then recheck 2025
  vs 2026 and refit HFA + urban + ENS (ticket in "Cloud nightly pipeline").
- Display only on the map: FFG-calibrated probability (sections 79-81, decision support), impact layer, limited
  calibration support flag (section 72).

**Days 2-3 afternoon update (cloud, 16:50Z, mode update20; experimental; `scripts/live_update20.py`):**
- T1 stack on 12Z GEFS + 06Z AI inputs (section 86) -> T1 low-rate maps -> **Q** (quantile match to the 00Z first
  guess per day / region / season; `models/qmap_u20t1.json`, sha256 458c6a3b...) -> the unchanged doctrine
  (G-conv/D2b) -> Model B HIGH gate -> small-area rule. The run fails rather than publish if Q did not run or any
  doctrine / HIGH invariant is violated (recorded in `meta_update.json`: `qmap_sha256`, `invariants`).
- Category outlines on the map layer "Days 2-3 update" (purple, dashed = Marginal), drawn only for runs with Q.
  Approved by the forecaster 2026-11-02 after section 87b (P1-P3) passed.
- **The 2026-11-02 16:50Z run is the first verified live T1+Q category-outline publication.** It was rechecked from
  its archive by `scripts/u20_record.py` on a runner (VALIDATION.md section 87b live record;
  `output/u20_record_20261102.txt`): the Q hash matches git and the static bundle, the order is confirmed, all
  invariants are 0, and the public grid and outlines are identical to the archived probabilities.
- **Qualification:** 11/02 was a quiet day (max .31 / .26, no Moderate, no HIGH candidate, no cell lowered by D2b),
  so it confirms the order, hashes and publication path, not behaviour at the 0.39 ceiling. That rests on the 10/31
  stress test (section 87b P3: the harness reproduced the archived update exactly; Q left 43 Day 2 regime cells above
  0.39 and D2b lowered all 43; synthetic cells 0.60 -> 0.39 and 0.80 -> 0.69) and on the per-run asserts. Recheck a
  later run with `python -m scripts.u20_record YYYY-MM-DD [map.json]` through a diag/* branch (the update's inputs
  exist only in the cloud state).
- Not adopted (section 87): Day 1 update categories (failed criteria 2-3) and Days 4-5 T45+Q.

**Kept separate from the afternoon update (neither changed by it):**
- The 00Z issued first guess above.
- Section 81: the FFG-scale first guess stays in shadow (`shadow81.txt` on the status branch). Category promotion
  only through the section 81 deployment test at its endpoint (live days only, >= 60 final-UFVS days or 2027-03-01,
  whichever is later; that test is pre-registered separately); the early-promotion path was dropped (forecaster,
  2026-11-01).

**Other live jobs:** informal Day 1 16Z update (14:30Z, mode update16; not validated); viewer + public map at 22:30Z
(provisional verification after WPC's ~21Z posting). Triggers: cron-job.org only. The four laptop "ML ERO ..."
scheduled tasks are still registered (state Ready); retiring them needs the user's OK.

**Open / next:**
- Scoring once final UFVS is in (~11/03-11/07), per lead, coverage and impacts separately (AUDIT_CASES.md): KC / SE
  KS (we carried Moderate, WPC Slight, forecaster ~25%), the Dakotas D2b case, Palm Bay FL (valid 11/01 likely hit:
  Slight from Day 4, Moderate from Day 2; valid 11/02 likely category miss), SE FL, SD/MN, MS/LA (provisional miss).
- Section 84 (prospective replication of the section 83 CAPE relationship) readout ~2027-08-31; section 81 keeps
  accumulating.
- Doctrine items to develop: training / repeat rounds (no storm-motion term live; section 34 not adopted). Magnitude
  and impacts are outside the stack.
- Offered, not started: P3 on the 11/01 afternoon run; ranking WPC-vs-ours disagreement; WPC reissue counts; the 16Z
  Day 1 update on the map; a ~16Z viewer job; deleting the stray release asset static-20261102T002345Z.tar.gz (needs OK).

## First guess (user's goal, 2026-10-12): a field to look at, put down, then tweak (history; see Current state)
- **(since 2026-10-13, early-detection scorecard, VALIDATION.md section 33) THE first guess = v2.0 base (Days 1-3; Days 4-5 v1.2) + Model B HIGH gate** (`day{N}_modelb20.npz`). The v1.2-based version below is now "Old first guess" behind the viewer toggle.
- First guess (v1.2 base, old) = v1.2 (live) categories + Model B HIGH gate (`scripts/live_modelb.py`, archive hook, switch
  `models/ENABLE_MODELB`, config `models/modelb_shadow.json`): HIGH only where Model B's P(>= 100-yr within 100 km)
  >= that lead's bar, v1.2 >= 40% and >= 3 connected cells (Days 1 and 3); Days 2, 4, 5 capped at MDT (gated cells shown
  at 69%). Viewer: first-guess row on top with notes when Model B removed/added HIGH; severity maps in "Why / why not
  HIGH"; challengers v2.0, v1.2L, v2.0L in shadow; older versions behind "show other versions".
- Evaluation phase (no new models) ~3-4 weeks: decisions ~Oct 26 (v2.0 vs v1.2 base) and ~Nov 9 (v1.2L/v2.0L,
  Model B HIGH calls). Next capability step after that: v2.1 (12Z/18Z HRRR updates + hi-res Day 2).

## Model as of 2026-10-11 (history; superseded by Current state)
- **v1.2 = the live first guess** (since the 2026-10-09 run): forward-model base + AIFS ENS/AIGEFS + GEFS member
  agreement + precip-type add-on, Days 1-5 (`scripts/live_v12.py`, `models/stack_v12.json`, VALIDATION.md section 17).
  Switch: `models/ENABLE_V12`.
- Also archived nightly for comparison: v1.0 (GEFS-only blend; Days 4-5 = the Days 1-5 model), v1.1, v1.4c
  (experimental, `models/ENABLE_V14`).
- **v2.0 = shadow, not live** (VALIDATION.md sections 25-26): Stage A LightGBM on the HRRR time-lagged set (2-run:
  18Z D-1 + 00Z, `models/v2a_hrrr_lgbm_2run.txt`) + Stage B stack with FFG ratios and AIFS Single, Days 1-3
  (`scripts/live_v20.py`, `models/stack_v20_shadow_2run.json`, switch `models/ENABLE_V20`, variant `models/V20_VARIANT`).
  Large backtest gains (Day 1 fair BSS .118 -> .144) but failed section 25 check 3 on 0.01-level differences;
  path to live = >= 2-week shadow under the amended +-0.02 tolerance, user's OK. Open concern: much hotter out west
  on the post-TC Rachel case (Oct 9-11) -> judge on WPC's verification for Oct 10-11.
- Viewer: `output/viewer/index.html` (all versions, area-matched and hybrid category views with >= 3-cell rule and
  low-support hatching, provisional verification, live reliability table). Rebuilt nightly, 6:30 pm, after scoring.

## Verification truth (important)
- UFVS from WPC GeoJSON: `data/processed/ufvs_v2_masked.npz` = all layers with frozen-precip mask (primary since §11); `ufvs_v2.npz` = all layers unmasked, `ufvs_ffg.npz` = ST4>FFG only (what WPC's
  daily images print), `ufvs.npz` = old buggy build (kept for reference). Env `ERO_UFVS_PATH` selects one.
- Full audit 2026-10-11 (VALIDATION.md section 24): WPC's printed coverages and BSS reproduced, timing peak at
  shift 0, independent re-implementation agrees, live/backtest/viewer pipelines agree. Missing vday1 days are
  recovered from WPC's vday2-5 copies in backtests and live scoring (`scripts/fill_ufvs_missing.recover_date`).
- Live scoring waits for final UFVS (valid + 5 days, section 21). MRMS stand-in = first looks only; it under-counts
  (West Oct-May catches ~0.1x of UFVS cells).
- Frozen precipitation: `ero/ptype.py` builds per-day MRMS frozen fraction (PrecipFlag snow + typed precip at surface
  temp <= 0 C, weighted by MRMS Pass2 QPE), 0.1-degree boxes, 2021+. Applied (section 11).

## Laptop scheduled tasks (history: the cloud pipeline runs these jobs since 2026-10-19; tasks still registered)
| Task | Time (local) | What |
|---|---|---|
| ML ERO live archive | 3:15 am | all versions incl. v2.0 shadow -> output/live/<init>/ |
| ML ERO live scoring | 4:15 am | final-UFVS scores -> output/live/scores_v2.csv, viewer rebuild |
| ML ERO HREF capture | 4:45 am | HREF ffri/eas/lpmm/pmmn -> data/processed/href (no public archive exists) |
| ML ERO viewer refresh | 6:30 pm | provisional verification after WPC's ~21Z posting |

## Roadmap (agreed 2026-10-11; history)
1. **v2.0 shadow** >= 2 weeks; judge the West (Oct 10-11 Rachel) on WPC's UFVS; then live with the user's OK.
2. **v2.1 update versions**: Day 1 16Z/01Z (12Z/18Z HRRR + observed MRMS so far) and Days 2-5 2030Z (12Z GEFS + 12Z AI).
   Needs the 12Z/18Z HRRR history (same pipeline, ~40-50 GB transfer). Rules first.
3. **Model B, category guidance — a separate model** (user decision): Model A (v1.2/v2.x) never sees WPC's outlooks
   and stays an independent probability forecast. Model B maps A's probabilities + a severity signal (NCEI Storm Events
   2002-2025: damage/injuries/deaths/rescues) + WPC's earlier outlooks + WPC's learned habits to suggested categories
   ("likely but not severe -> MDT, not HIGH"). Judged on verification and agreement with WPC's issuance.
   Working definition from WPC practice (local notes: output/notes/wpc_ero_training_deck.md): HIGH needs both P >= 70%
   and high confidence in >= 100-yr ARI rain (24 h generally, 6 h urban) -> needs 100-yr ARI grids (NOAA Atlas 14).
6. **WPC's prototype verification site** (test_scripts/ero-verification): 2.5-km layers incl. PP under
   verification/ero_verif_updated/geojson/<end>/<layer>_s<start>_e<end>.geojson. Validate against the current source
   before using (it is a prototype); natural basis for scoring on WPC's grid.
4. **Before sharing anything**: score on WPC's ~10-km grid; compare with CSU-MLP via WPC's printed site scores
   (`data/raw/site_scores`); CSU's own pages (schumacher.atmos.colostate.edu/hilla/csu_mlp) for case maps.
5. **Next summer**: Southeast warm-season recalibration with two summers of AI data (section 23 note: no more tuning
   on the Jul-Oct 2026 held-back months). Optional: NWM soil saturation if FFG-based v2.x still errs on soils.

## Gotchas learned the hard way
- ECMWF `.index` files before ~mid-2026 are several sub-indexes concatenated (offsets restart at 0): `aiens.download_ep`
  shifts each segment. The AWS bucket throttles ("SlowDown"); the Google mirror doesn't.
- NOAA AIGEFS `.idx` offsets are wrong for 2026-04-01..16: `aiens._scan_for_apcp` walks the GRIB headers instead.
- PowerShell `*>` writes UTF-16 logs; the watchdog decodes them.
- Write files with `encoding="utf-8"` (Windows cp1252 default breaks on symbols).
- Scheduled tasks (see the table above: 03:15 archive, 04:15 scoring, 04:45 HREF, 18:30 viewer) run on the laptop; re-create them on
  a new machine (`scripts/live_archive.py`, `scripts/score_live.py`, `scripts/href_capture.py`, `scripts/viewer.py`).

## Session log 2026-10-14 (kept current because the app hung/restarted several times; read this first)
- LIVE from the 2026-10-15 03:15 run: low-rate map R-east (section 36b) + cool-season West map (36c) in
  models/lowrate_cal.json ("live": true), applied in scripts/live_modelb.lowrate to v2.0 Days 1-3.
- Truth v2w (West Oct-May without ST4 > ARI-only hits; user decision) = internal truth option ERO_TRUTH=ufvs_v2w_masked.
- Not adopted: 36 (national refit), 37 (impact gate), 38 (WPC-habit layer), 39 (AIGEFS fallback). Trade-off table for the
  habit trim: output/habit_tradeoff.txt (user leaning: off or X=.5; undecided).
- Findings: WPC 0.66x our skill on UFVS, ~1x on FFW (output/philosophy_test.txt); WPC prefers impact-backed hits 2-4x
  (output/impact_preference.txt); our MDT 3-13x WPC's area (output/ffw_yardsticks.txt).
- Viewer: by-valid-day progression (Day 5 -> Day 1, first guess + WPC 08Z categories + verification).
- Open plan (agreed with user): (1) impact layer in the viewer, display only (output/impact_layer.txt exists — check
  status); (2) AIGEFS fallback = section 39, done, not adopted; (3) after verification (Oct 13 tonight, Oct 14 tomorrow
  ~21Z): re-score OK ring vs core, S MO-WV corridor, N New England, NW CO, Days 2-3 top end; Oct 15 W TX; (4) inputs:
  30-60 day Stage IV dryness, snow fraction (data/processed/terrain_hyps.npz ready); (5) park "train on impacts".
- Case notes: output/case_log.md (local, not in git).
- 14:29 EDT: claude.exe hung and was closed by Windows; since then .git/index and .git/COMMIT_EDITMSG are held by the
  kernel (PID 4) -> commits fail. Section 39 outcome text sits uncommitted in VALIDATION.md. After a reboot: commit it
  (git add VALIDATION.md && git add -f output/aigefs_fallback.txt && commit/push).
- 14:45 EDT: git works again (commit b3928db: section 39 outcome + this log). Impact layer dry-run on a scratch copy of
  the Oct 14 run OK (Day 1 max .57, OK-focused; NW CO and the MO-OH Valley corridor drop out) -> nightly hook safe.

## Session log 2026-10-15 (read first)
- LIVE in the first guess from the 2026-10-16 03:15 run (Days 1-3): R-east low-rate maps (36b) + cool-season West map
  (36c) [models/lowrate_cal.json] + doctrine gate G-conv (42) [models/doctrine_gate.json, scripts/live_modelb.doctrine]
  + Model B HIGH gate + small-area rule. Impact layer display only. Dryness shadow (40b) live as a viewer row
  [models/ENABLE_V20D, stack_v20_dry_2run.json, day{N}_v20d / day{N}_modelb20d]; enters the first guess only after >= 21
  live days not worse on the two-truth scorecard (standing standard). Check the first 2026-10-16 run's meta files
  (meta_modelb20.json: lowrate_map, doctrine_gate; meta_v20.json: v20d_max_prob) and the viewer rows.
- Not adopted today: 40 (dryness+snow on v2w refit; confounded), 41 (low-impact cap, too small), 43 (WPC-weighted truth
  collapses categories); impact-calibrated category view withdrawn (MDT on 20/373 days). 40b failed its own rule by
  .0007 = noise (bootstrap SD .0026) -> shadow.
- Standing evaluation standard (VALIDATION.md, before section 44): impact-primary, detection protected, coverage cost
  <= 3%. Use it for every new test.
- Findings: office-scale categories ~one level hot vs WPC (output/office_scale.txt); 45% of our SLGT+ objects unmatched
  vs 15% WPC; WPC ~30-50 km east bias, ours smaller (output/displacement.txt); WPC's UFVS LSRFLASH == USGS files.
  SUPERSEDED 2026-10-16 (position bug): ~half a category hot; 30-33% unmatched vs 18% WPC; see EXPERIMENTS correction.
- Viewer: sticky bar, prev/next, slider, arrow keys, M toggles run/valid-day view; two-truth scorecard; progression view.
- New data: data/raw/nws_cwa (CWA bounds), data/raw/watch_iem (flood watches), data/raw/ffw_iem(+_live), dryness
  (data/processed/st4_cell_daily.npz, dryness/), snowfrac/, terrain_hyps.npz.
- Pending: Oct 14 provisional UFVS (~21Z Oct 15) and the W TX Oct 15 re-score (after 12Z Oct 16; ring vs core, impact
  layer vs first guess, our 26-35 MDT cells vs WPC's 13). Ideas not started: HREF Day-1 input (needs history), PW
  standardized anomaly, training index (Corfidi angle + inflow), IEM LSR typetext for flash vs flood.
- Case notes: output/case_log.md (local). WPC training material summaries: output/notes/wpc_ero_training_deck.md (local).

## Cloud nightly pipeline (2026-10-19)
The deployed nightly run, scoring, HREF capture and viewer now run in GitHub Actions (`.github/workflows/nightly.yml`,
triggered only by cron-job.org workflow_dispatch: 07:05Z nightly + 07:45Z retry + 14:30Z update16 + 22:30Z viewer;
GitHub's own schedule removed 2026-10-22 - its runs fired hours late), so the laptop need not be on. Development, refits, reruns and model versions
stay on the laptop.
- State between runs: private releases `static` (models/ + 6 fixed inputs; re-upload after any deployment:
  `python -m scripts.cloud_state pack-static X.tar.gz` then `python -m scripts.cloud_upload static X.tar.gz`),
  `state` (rolling, newest 14 kept), `href` (HREF captures). The laptop cannot install gh (org policy), so uploads go
  through git: `scripts/cloud_upload.py` pushes upload/* branches, `.github/workflows/upload.yml` attaches them.
- On demand from the laptop: `git push origin master:refs/heads/run/nightly` (or `run/nightly-YYYY-MM-DD`,
  `run/viewer`); the Actions page also has a Run workflow button.
- Reading results without the API: `git fetch origin status` (STATUS.txt, logs, per-grid sums of the latest init),
  `python -m scripts.pull_cloud_results [--compare]` (last 5 inits from the `results` branch).
- Debugging on the runner: push a commit with DIAG.sh to diag/<name>; output on the `status-diag` branch.
- Linux-only fix: pyproj must load before eccodes (ero/__init__.py), else segfault / double free.
- Verified: from-scratch local run reproduced all 135 arrays of 2026-10-18; the cloud run matched the laptop on all
  75 grids (sum 1e-3, max 1e-5) and on all 290 .npz of the last 5 inits.
- Pending: public site (needs repo `ml-ero-site` + secret SITE_TOKEN + variable SITE_REPO, user steps); a few nights
  of laptop/cloud side-by-side, then retire the four "ML ERO ..." scheduled tasks on the laptop.
- 2026-10-19: the first scheduled night fired no runs (07:05Z/07:40Z; no failure, no run); run by hand at 12:30Z
  (late). Added 08:35Z and 10:15Z retries. Oct 19 cloud vs laptop: 299/302 .npz identical; v1.0 day1-3 differ by
  <= 0.001 (p2 only; inputs re-downloaded and identical, so a Linux/Windows numeric effect on near-threshold tree
  splits of the old v1.0 model; deployed products identical).
- 2026-10-23: LIVE first guess now v2.0 HFA (VALIDATION.md section 54): + HRRR placement, low-end FFG (cell 5th
  percentile of the 5-km 00Z FFG, scripts/ffg_q05.py), forecast antecedent; models/V20_STACK -> stack_v20_hfa_2run.json,
  maps refit (lowrate_cal.json; pre-HFA kept as lowrate_cal_pre_hfa.json). Day 3 HIGH off since 2026-10-22.
- 2026-10-30: LIVE Days 4-5 base = E2 (VALIDATION.md section 66): v1.2 design + the previous day's 12Z EPS (low-threshold
  24-h probabilities; data/ai/ifsens_ep12_<init>.npz pulled nightly by scripts/eps12_pull.pull), models/stack_e2.json,
  W maps "w_maps_e2" in models/d45_fixes.json; falls back to v1.2 + w_maps when the EPS file is missing (run DEGRADED).
  EPS history 2023-01-18 onward is local (2023 0.4-deg files from the Planetary Computer mirror; Feb 2024 missing).
- DEPLOY PROCEDURE (since 2026-10-24): after ANY change in models/ or a static data file: `python -m scripts.run_health write
  "<what was approved>"`, then pack-static + cloud_upload static. The cloud blocks the archive if the bundle differs from
  models/MANIFEST.json (missing / changed / unexpected files); the site then shows STALE. Run health per run in meta.json.
- TICKET (before 2027-06-01): the dormant section 55b summer stack (models/V20_SEASONAL.json) is HFA + ECMWF ENS
  WITHOUT urban columns - refit and retest HFA + urban + ENS, or summer days silently lose the urban gain.
- 2026-10-24: LIVE first guess = v2.0 HFA + urban (section 56): models/V20_STACK -> stack_v20_hfa_u_2run.json, maps
  lowrate_cal.json (refit; pre-urban kept as lowrate_cal_hfa_pre_u.json), urban grid data/processed/urban_frac.npz in the
  static bundle. Note: a few models/ files are tracked in git (lowrate_cal.json etc.) and the cloud checkout restores them
  before the static bundle is unpacked - keep tracked copies in sync or untracked (ENABLE_V20D bit us on 2026-10-24).
- 2026-10-23: shadows retired (models/retired/); section 55b seasonal switch models/V20_SEASONAL.json is DORMANT until
  2027-06-01 (Jun-Sep valid days: HFA + ECMWF ENS instability). TODO before June 2027: recheck the 2025-vs-2026 split
  (2025 Jul-Sep slightly worse, 2026 better) and whether a weather-based key can replace the calendar.
- 2026-10-22: REFS backfilled from the AWS operational bucket (s3://noaa-rrfs-ops-pds, refs from 2026-08-12 18Z;
  scripts/refs_backfill.py, identical to the NOMADS capture for 2026-10-20 00Z) - local data/processed/refs only.
  NAM nest Day 1 APCP 2021-09-16..2026-10-10 in data/processed/namnest (poor man's HREF check: not viable).
- 2026-10-20: REFS capture added next to HREF (scripts/href_capture.py; data/processed/refs, cloud release "refs").
  REFS replaces HREF (SCN 26-48; planned Oct 6, slipped to Nov 2026); read from refs/prod, else refs/para. Same
  products/keys as HREF, forecast hours 1-60, ARI 1/2/5/10/25/50/100 yr; ~10 MB per cycle. SPC's HREF viewer archive
  (2017-) is images only; no NOAA open-data HREF archive exists (AWS has only an RRFS retro bucket), so our captures
  are the only HREF/REFS archive. First look (6 verified days): HREF P(>FFG) / P(>2-yr ARI) rank Day-1 events below the
  first guess (AUC 0.93-0.98 vs 0.987) but caught the 2026-10-20 S AZ MRGL signal the first guess missed.
- 2026-10-21: INFORMAL Day 1 16Z update (scripts/live_update.py; workflow mode update16, cron-job.org dispatch 14:30Z
  with inputs {"mode":"update16"}): the 00Z Day 1 first guess recomputed with the 06Z + 12Z HRRR (Stage A + v2.0 HRRR
  inputs) in place of 18Z + 00Z; everything else from the 00Z run; output/updates/<init>_16z; viewer row "First guess,
  Day 1 16Z update (informal ...)". Not validated (models fit on 18Z/00Z HRRR). Input timing measured 2026-10-20/21: 12Z
  HRRR f24 ~13:20-13:30Z; 06Z GEFS ~10:00Z; 06Z AIFS 12:24Z, AIGEFS 12:49Z, AIFS ENS ep 13:42Z; FFG 12Z mosaic 17:38Z
  (06Z: 11:38Z); 12Z HREF 15:14Z, REFS 15:35Z. Next: Days 2-3 (then 4-5) 2030Z update at ~19:25Z (12Z GEFS 16:44Z, 12Z
  AIFS 18:24Z, 12Z AIGEFS 19:17Z, 12Z FFG 17:38Z; 12Z AIFS ENS 20:23Z and 12Z ECMWF 19:35/20:05Z too late), then the
  01Z Day 1 update at ~00:30Z; proper 12Z/18Z-trained versions after the 12Z/18Z HRRR history backfill.
