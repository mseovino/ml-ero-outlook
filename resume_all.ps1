# Restart every resumable download and its watchdog (each job skips files that already exist).
Set-Location $PSScriptRoot
$py = ".\.venv\Scripts\python.exe"
$env:PYTHONIOENCODING = "utf-8"
Start-Process -WindowStyle Hidden -FilePath $py -ArgumentList "-u", "-m", "scripts.ptype_run" -RedirectStandardOutput data\ptype_resume.log -RedirectStandardError data\ptype_resume.err
Start-Process -WindowStyle Hidden -FilePath "powershell" -ArgumentList "-NoProfile", "-Command", "& $py -u -m ero download-ai --model ifsens_ep --start 2024-02-01 --end 2026-10-07 > data\ifs_resume_gcs.log; & $py -u -m ero download-ai --model ifsens_ep --start 2023-01-18 --end 2024-01-31 > data\ifs_resume_aws.log; & $py -u -m ero download-ai --model aifsens_ep --start 2025-07-02 --end 2026-10-07 > data\aifs_resume.log"
Write-Host "started; watch with:  $py -u -m scripts.watchdog ptype   and   $py -u -m scripts.watchdog ai"
