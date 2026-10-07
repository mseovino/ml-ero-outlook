# Waits for any running GEFS downloads, then runs the full pipeline end to end.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = ".\.venv\Scripts\python.exe"

function Downloaders { @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match "download" }) }
while ((Downloaders).Count -gt 0) { Start-Sleep 20 }

Write-Host "== retry pass for any failed cycles"
& $py -u -m ero download-gefs --start 2021-01-01 --end 2025-12-31 --workers 32
Write-Host "== extras retry pass"; & $py -u -m ero download-extras --start 2021-01-01 --end 2025-12-31
Write-Host "== antecedent retry pass"; & $py -u -m ero download-antecedent --start 2021-01-01 --end 2025-12-31
Write-Host "== mrms retry pass"; & $py -u -m ero download-mrms --start 2021-01-01 --end 2025-12-31
Write-Host "== labels";   & $py -u -m ero labels --years 2021 2022 2023 2024 2025
Write-Host "== dataset";  & $py -u -m ero dataset
Write-Host "== train";    & $py -u -m ero train
Write-Host "== verify (all months)";  & $py -u -m ero verify
Copy-Item output\verification.md output\verification_all_months.md -Force
Copy-Item output\reliability.png output\reliability_all_months.png -Force
Write-Host "== verify (warm season May-Sep)";  & $py -u -m ero verify --months 5 6 7 8 9
Write-Host "== cases"
foreach ($d in "2021-08-21", "2022-07-27", "2023-07-10", "2025-07-03") { & $py -u -m ero case --init $d }
Write-Host "== real-time forecast"; & $py -u -m ero forecast
Write-Host "== DONE"
