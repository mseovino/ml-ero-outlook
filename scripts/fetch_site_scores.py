"""Download WPC ERO-verification images (WPC ERO, CSU-MLP v2022, CSU-MLP v2022-UFVS) for a sample of days, so the
daily scores printed on them can be read (scripts/read_site_scores.py). Gentle on the server: 4 parallel requests.

    python -m scripts.fetch_site_scores [n_days]
"""
import datetime as dt
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

from ero import config as C, ufvs

BASE = "https://www.wpc.ncep.noaa.gov/verification/ero_verif/images/daybyday"
OUT = C.RAW / "site_scores"
OUT.mkdir(parents=True, exist_ok=True)
PRODUCTS = {  # name: (file prefix, issuance-hour tag by lead day)
    "WPC": ("ALL_EROwST4gFFG", {1: "12", 2: "12", 3: "12"}),
    "CSU_UFVS": ("ALL_CSUopUFVSv2022wALL", {1: "09", 2: "00", 3: "00"}),
    "CSU": ("ALL_CSUopv2022wALL", {1: "09", 2: "00", 3: "00"}),
}


def fetch(job):
    prod, d, day = job
    prefix, hr = PRODUCTS[prod]
    path = OUT / f"{prod}_{d:%Y%m%d}_d{day}.png"
    if path.exists():
        return True
    url = f"{BASE}/{prefix}_{d:%Y%m%d}12_to_{d + dt.timedelta(days=1):%Y%m%d}12_vday{day}_vhr{hr[day]}.png"
    for _ in range(3):
        try:
            r = requests.get(url, timeout=60)
            if r.status_code == 200:
                path.write_bytes(r.content)
                return True
            if r.status_code == 404:
                return False
        except requests.RequestException:
            pass
    return False


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    U = ufvs.load()
    days = [d for d in sorted(U) if 20250101 <= d <= 20261004]
    pick = sorted(np.random.default_rng(7).choice(days, size=min(n, len(days)), replace=False).tolist())
    jobs = [(p, dt.date(d // 10000, d // 100 % 100, d % 100), day) for d in pick for p in PRODUCTS for day in (1, 2, 3)]
    with ThreadPoolExecutor(4) as ex:
        ok = sum(ex.map(fetch, jobs))
    (OUT / "sample_days.txt").write_text("\n".join(str(d) for d in pick))
    print(f"{ok}/{len(jobs)} images for {len(pick)} days")


if __name__ == "__main__":
    main()
