# Retrain with UFVS-calibrated labels and verify against both our labels and UFVS.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = ".\.venv\Scripts\python.exe"
Write-Host "== labels";  & $py -u -m ero labels --years 2021 2022 2023 2024 2025
Write-Host "== dataset"; & $py -u -m ero dataset
Write-Host "== train";   & $py -u -m ero train
Write-Host "== verify (labels)"; & $py -u -m ero verify
Write-Host "== verify (UFVS, all months)"; & $py -u -m ero verify --truth ufvs
Copy-Item output\verification_ufvs.md output\verification_ufvs_all_months.md -Force
Write-Host "== verify (UFVS, May-Sep)"; & $py -u -m ero verify --truth ufvs --months 5 6 7 8 9
Write-Host "== recent case + live"; & $py -u -m scripts.case_recent 2026-09-28; & $py -u -m ero forecast
Write-Host "== DONE"
