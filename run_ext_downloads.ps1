# Days 4-5 extension downloads (forecast hours 90-132); v1.0 caches untouched. Safe to rerun.
Set-Location $PSScriptRoot
$py = ".\.venv\Scripts\python.exe"
$jobs = @(
    @("download-ext", "--start", "2021-01-01", "--end", "2022-12-31"),
    @("download-ext", "--start", "2023-01-01", "--end", "2024-12-31"),
    @("download-ext", "--start", "2025-01-01", "--end", "2026-10-06"),
    @("download-v3", "--ext", "--source", "operational", "--start", "2021-01-01", "--end", "2023-12-31"),
    @("download-v3", "--ext", "--source", "operational", "--start", "2024-01-01", "--end", "2026-10-06"),
    @("download-v3", "--ext", "--source", "reforecast", "--start", "2002-01-01", "--end", "2004-12-31", "--every", "2"),
    @("download-v3", "--ext", "--source", "reforecast", "--start", "2005-01-01", "--end", "2007-12-31", "--every", "2"),
    @("download-v3", "--ext", "--source", "reforecast", "--start", "2008-01-01", "--end", "2010-12-31", "--every", "2"),
    @("download-v3", "--ext", "--source", "reforecast", "--start", "2011-01-01", "--end", "2013-12-31", "--every", "2"),
    @("download-v3", "--ext", "--source", "reforecast", "--start", "2014-01-01", "--end", "2016-12-31", "--every", "2"),
    @("download-v3", "--ext", "--source", "reforecast", "--start", "2017-01-01", "--end", "2019-12-31", "--every", "2")
)
$i = 0
$procs = foreach ($j in $jobs) {
    $i++
    $log = "data\ext_$i`_$($j[0]).log"
    Start-Process -PassThru -WindowStyle Hidden -FilePath $py -ArgumentList (@("-u", "-m", "ero") + $j) `
        -RedirectStandardOutput $log -RedirectStandardError "$log.err"
}
& $py -c "from ero import wpc; wpc.build(list(range(2021, 2027)), days=(1, 2, 3, 4, 5), out=wpc.WPC15_PATH)"
$procs | Wait-Process
Write-Host "== retry passes"
foreach ($j in $jobs) { & $py -u -m ero @j 2>&1 | Select-String -Pattern "FAILED" | Select-Object -Last 2 }
Write-Host "== DONE ext: v2 $((Get-ChildItem data\gefs\gefsextx_*.npz).Count), v3 $((Get-ChildItem data\gefs\gefs3ext_*.npz).Count)"
