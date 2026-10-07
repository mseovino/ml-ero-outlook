# Fully clean v2 forward test on 2025: MRMS thresholds calibrated on UFVS Jun-Dec 2024 only, PWAT climatology
# through 2024-05-31 only, separate label/dataset/model files (production files untouched).
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = ".\.venv\Scripts\python.exe"
function Step($name, [scriptblock]$b) { Write-Host "== $name"; & $b; if ($LASTEXITCODE -ne 0) { Write-Host "== FAILED at $name"; exit 1 } }
$env:CAL_END = "20241231"; $env:CAL_OUT = "models\mrms_pixels_2024cal.json"
Step "calibrate (Jun-Dec 2024)" { & $py -u -m scripts.calibrate_to_ufvs }
Remove-Item Env:CAL_END, Env:CAL_OUT
$env:ERO_MRMS_PIXELS_JSON = "models\mrms_pixels_2024cal.json"
$env:ERO_LABELS_PATH = "data\processed\labels_2024cal.npz"
$env:ERO_DATASET_PATH = "data\processed\dataset_2024cal.parquet"
$env:ERO_CLIM_PATH = "models\pwat_clim_2024cal.npz"
$env:ERO_CLIM_END = "20240531"
$env:ERO_V2FWD_TAG = "_2024cal"
Step "labels" { & $py -u -m ero labels --years 2021 2022 2023 2024 2025 }
Step "dataset" { & $py -u -m ero dataset }
Step "v2 forward train" { & $py -u -m scripts.v2_forward }
Step "verify" { & $py -c "from ero import verify, config as C; verify.run(truth='ufvs', path=C.PROCESSED/'v3'/'v2_forward_2024cal_pred.parquet', tag='_v2fwd_clean_test2025')" }
Write-Host "== CLEAN V2 DONE"
