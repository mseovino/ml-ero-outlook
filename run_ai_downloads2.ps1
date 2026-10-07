# AI / multi-model ensemble history (restart, 2026-10-07): NOAA AIGEFS in 3 parallel processes; ECMWF products in ONE
# paced process (their bucket throttles bursts), AIFS ENS first, then IFS ENS; then retry passes.
Set-Location $PSScriptRoot
$py = ".\.venv\Scripts\python.exe"
$jobs = @(
    @("download-ai", "--model", "aigefs", "--start", "2025-06-01", "--end", "2025-11-30"),
    @("download-ai", "--model", "aigefs", "--start", "2025-12-01", "--end", "2026-05-31"),
    @("download-ai", "--model", "aigefs", "--start", "2026-06-01", "--end", "2026-10-07")
)
$i = 0
$procs = foreach ($j in $jobs) { $i++; Start-Process -PassThru -WindowStyle Hidden -FilePath $py -ArgumentList (@("-u", "-m", "ero") + $j) -RedirectStandardOutput "data\ai2_$i.log" -RedirectStandardError "data\ai2_$i.log.err" }
& $py -u -m ero download-ai --model aifsens_ep --start 2025-07-02 --end 2026-10-07 2>$null | Out-File -Encoding utf8 data\ai2_aifsens_ep.log
& $py -u -m ero download-ai --model ifsens_ep --start 2023-01-18 --end 2026-10-07 2>$null | Out-File -Encoding utf8 data\ai2_ifsens_ep.log
$procs | Wait-Process
Write-Host "== retry passes"
foreach ($m in @(@("aigefs", "2025-06-01"), @("aifsens_ep", "2025-07-02"), @("ifsens_ep", "2023-01-18"))) { & $py -u -m ero download-ai --model $m[0] --start $m[1] --end 2026-10-07 2>$null | Select-String FAILED | Select-Object -Last 3 }
Write-Host "== DONE ai: aigefs $((Get-ChildItem data\ai\aigefs_*.npz).Count), aifsens_ep $((Get-ChildItem data\ai\aifsens_ep_*.npz).Count), ifsens_ep $((Get-ChildItem data\ai\ifsens_ep_*.npz).Count)"
