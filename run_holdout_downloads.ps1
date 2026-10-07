# Download everything the 2026 holdout needs (GEFS main + extras, MRMS antecedent rain, WPC EROs).
# Safe to rerun: every step skips files it already has.
Set-Location $PSScriptRoot
$py = ".\.venv\Scripts\python.exe"
$jobs = @(
    @("download-gefs", "2026-01-01", "2026-03-31"),
    @("download-gefs", "2026-04-01", "2026-06-30"),
    @("download-gefs", "2026-07-01", "2026-10-06"),
    @("download-extras", "2026-01-01", "2026-05-15"),
    @("download-extras", "2026-05-16", "2026-10-06"),
    @("download-antecedent", "2026-01-01", "2026-10-06")
)
$procs = foreach ($j in $jobs) {
    $log = "data\holdout_$($j[0])_$($j[1]).log"
    Start-Process -PassThru -WindowStyle Hidden -FilePath $py -ArgumentList "-u", "-m", "ero", $j[0], "--start", $j[1], "--end", $j[2] `
        -RedirectStandardOutput $log -RedirectStandardError "$log.err"
}
& $py -u -m ero wpc --years 2021 2022 2023 2024 2025 2026
$procs | Wait-Process
# retry pass for anything that failed mid-way
& $py -u -m ero download-gefs --start 2026-01-01 --end 2026-10-06
& $py -u -m ero download-extras --start 2026-01-01 --end 2026-10-06
& $py -u -m ero download-antecedent --start 2026-01-01 --end 2026-10-06
$n = (Get-ChildItem data\gefs\gefs_2026*.npz).Count; $x = (Get-ChildItem data\gefs\gefsx_2026*.npz).Count
Write-Host "== DONE: 2026 GEFS main $n, extras $x"
