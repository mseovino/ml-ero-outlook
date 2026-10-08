# One-time setup on a new Windows machine: Python 3.14 must already be installed (python.org, "Add to PATH").
Set-Location $PSScriptRoot
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# smoke test: imports, GRIB decoding, data present
.\.venv\Scripts\python.exe -c "import eccodes, lightgbm, cartopy, pandas; from ero import config as C, grid, ufvs; print('imports ok; UFVS days', len(ufvs.load())); import shutil; print('free GB', round(shutil.disk_usage(C.DATA).free/1e9))"
