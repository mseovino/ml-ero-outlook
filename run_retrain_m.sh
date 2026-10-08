#!/usr/bin/env bash
# Retrain "v1.0m": masked labels, strictly forward climatologies, Days 1-5 (VALIDATION.md section 16).
# All outputs use new names (_d15m) so nothing the live archive uses is touched.
set -u
cd "$(dirname "$0")"
PY=.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
export ERO_LEAD_DAYS=1,2,3,4,5 ERO_WPC_PATH=data/processed/wpc_ero_d15.npz
step() { echo "== $1 ($(date +%H:%M))"; shift; "$@" || { echo "== FAILED: $*"; exit 1; }; }
# v2 half
export ERO_LABELS_PATH=data/processed/labels_2024cal_masked.npz ERO_DATASET_PATH=data/processed/dataset_d15m.parquet
export ERO_CLIM_PATH=models/pwat_clim_d15m.npz ERO_CLIM_END=20240531 ERO_V2FWD_TAG=_d15m
step "v2 dataset" $PY -u -m ero dataset
step "v2 forward train" $PY -u -m scripts.v2_forward
# v3 half
export ERO_V3_TAG=_d15m ERO_LABELS3_PATH=data/processed/labels3_masked.npz ERO_CLIM3_PATH=models/pwat_clim3_d15m.npz
step "v3 clim/tables/train/predict/verify" $PY -u -m scripts.run_v3 --from clim
step "evaluate vs current (fair format)" $PY -u -m scripts.eval_retrain_m
echo "== RETRAIN DONE ($(date +%H:%M))"
