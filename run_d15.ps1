# Days 1-5 forward experiment (2025 test), all outputs tagged _d15; v1.0 artifacts untouched.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = ".\.venv\Scripts\python.exe"
function Step($name, [scriptblock]$b) { Write-Host "== $name"; & $b; if ($LASTEXITCODE -ne 0) { Write-Host "== FAILED at $name"; exit 1 } }
$env:ERO_LEAD_DAYS = "1,2,3,4,5"
$env:ERO_WPC_PATH = "data\processed\wpc_ero_d15.npz"
# --- v2 half (clean 2024-calibrated MRMS labels, climatology through 2024-05) ---
$env:ERO_LABELS_PATH = "data\processed\labels_2024cal.npz"
$env:ERO_DATASET_PATH = "data\processed\dataset_d15.parquet"
$env:ERO_CLIM_PATH = "models\pwat_clim_d15.npz"
$env:ERO_CLIM_END = "20240531"
$env:ERO_V2FWD_TAG = "_d15"
Step "v2 dataset (days 1-5)" { & $py -u -m ero dataset }
Step "v2 forward train (days 1-5)" { & $py -u -m scripts.v2_forward }
# --- v3 half (forward labels/ARI/climatology) ---
$env:ERO_V3_TAG = "_d15"
Step "v3 tables/train/predict/verify (days 1-5)" { & $py -u -m scripts.run_v3 --from tables }
# --- blend + verification ---
Step "blend" { & $py -u -m scripts.blend_d15 }
Write-Host "== D15 DONE"
