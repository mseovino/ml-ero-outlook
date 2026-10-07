# Era-consistent v3 inputs: operational GEFS control + 5 members (2021-2026, daily) and the GEFSv12 reforecast
# (2002-2019, every other day). Safe to rerun: cached cycles are skipped; stops if free disk < 150 GB.
Set-Location $PSScriptRoot
$py = ".\.venv\Scripts\python.exe"
$jobs = @(
    @("operational", "2021-01-01", "2022-12-31", 1),
    @("operational", "2023-01-01", "2024-12-31", 1),
    @("operational", "2025-01-01", "2026-10-06", 1),
    @("reforecast", "2002-01-01", "2006-06-30", 2),
    @("reforecast", "2006-07-01", "2010-12-31", 2),
    @("reforecast", "2011-01-01", "2015-06-30", 2),
    @("reforecast", "2015-07-01", "2019-12-31", 2)
)
$procs = foreach ($j in $jobs) {
    $log = "data\v3_$($j[0])_$($j[1]).log"
    Start-Process -PassThru -WindowStyle Hidden -FilePath $py `
        -ArgumentList "-u", "-m", "ero", "download-v3", "--source", $j[0], "--start", $j[1], "--end", $j[2], "--every", $j[3] `
        -RedirectStandardOutput $log -RedirectStandardError "$log.err"
}
$procs | Wait-Process
$o = (Get-ChildItem data\gefs\gefs3_202*.npz).Count; $r = (Get-ChildItem data\gefs\gefs3_20[01]*.npz).Count
Write-Host "== DONE: v3 operational $o, reforecast $r"
