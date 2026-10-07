# All overnight downloads in parallel, then retry passes. Safe to rerun (everything skips cached files).
Set-Location $PSScriptRoot
$py = ".\.venv\Scripts\python.exe"
$jobs = @(
    # 2026 holdout (original v2 inputs)
    @("download-gefs", "--start", "2026-01-01", "--end", "2026-05-15"),
    @("download-gefs", "--start", "2026-05-16", "--end", "2026-10-06"),
    @("download-extras", "--start", "2026-01-01", "--end", "2026-10-06"),
    # era-consistent v3 inputs
    @("download-v3", "--source", "operational", "--start", "2021-01-01", "--end", "2022-12-31"),
    @("download-v3", "--source", "operational", "--start", "2023-01-01", "--end", "2024-12-31"),
    @("download-v3", "--source", "operational", "--start", "2025-01-01", "--end", "2026-10-06"),
    @("download-v3", "--source", "reforecast", "--start", "2002-01-01", "--end", "2004-12-31", "--every", "2"),
    @("download-v3", "--source", "reforecast", "--start", "2005-01-01", "--end", "2007-12-31", "--every", "2"),
    @("download-v3", "--source", "reforecast", "--start", "2008-01-01", "--end", "2010-12-31", "--every", "2"),
    @("download-v3", "--source", "reforecast", "--start", "2011-01-01", "--end", "2013-12-31", "--every", "2"),
    @("download-v3", "--source", "reforecast", "--start", "2014-01-01", "--end", "2016-12-31", "--every", "2"),
    @("download-v3", "--source", "reforecast", "--start", "2017-01-01", "--end", "2019-12-31", "--every", "2"),
    # Stage IV for labels (IEM, 4 workers)
    @("download-stage4", "--start", "2002-07-01", "--end", "2026-10-06", "--workers", "6")
)
$i = 0
$procs = foreach ($j in $jobs) {
    $i++
    $log = "data\overnight_$i`_$($j[0]).log"
    Start-Process -PassThru -WindowStyle Hidden -FilePath $py -ArgumentList (@("-u", "-m", "ero") + $j) `
        -RedirectStandardOutput $log -RedirectStandardError "$log.err"
}
$procs | Wait-Process
Write-Host "== retry passes"
foreach ($j in $jobs) { & $py -u -m ero @j 2>&1 | Select-String -Pattern "FAILED|STOP" | Select-Object -Last 3 }
$s = @{
    gefs2026 = (Get-ChildItem data\gefs\gefs_2026*.npz).Count; extras2026 = (Get-ChildItem data\gefs\gefsx_2026*.npz).Count
    v3ops = (Get-ChildItem data\gefs\gefs3_202*.npz).Count; v3ref = (Get-ChildItem data\gefs\gefs3_20[01]*.npz).Count
    stage4 = (Get-ChildItem data\processed\stage4\st4_*.npz).Count
}
Write-Host "== DONE $($s | ConvertTo-Json -Compress)"
