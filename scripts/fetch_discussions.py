"""Fetch NWS text products (IEM AFOS archive) for the AUDIT_CASES events: WPC ERDs (QPFERD), MPDs (FFGMPD) and WFO
AFDs, into data/raw/discussions/<case>/<PIL>.txt. Reading only: NWS text is paraphrased in the repo, never reproduced,
never a model input.   python -m scripts.fetch_discussions
"""
import datetime as dt

import requests

from ero import config as C

OUT = C.RAW / "discussions"
URL = "https://mesonet.agron.iastate.edu/cgi-bin/afos/retrieve.py"
# case: (valid dates, WFOs)
CASES = {
    "sierra_nv_az_1031": (["2026-10-31"], ["HNX", "STO", "REV", "VEF", "PSR", "FGZ", "TWC", "LOX", "SGX"]),
    "gulf_1031": (["2026-10-31"], ["LIX", "JAN", "LCH", "MOB"]),
    "sw_fl_1101": (["2026-11-01"], ["GJT", "PUB", "BOU", "FGZ", "PSR", "TWC", "ABQ", "MLB", "MFL"]),
    "plains_1102": (["2026-11-02"], ["EAX", "TOP", "ICT", "TSA", "SGF", "OUN", "ABR", "FSD", "MPX", "FGF", "BIS", "MLB", "MFL"]),
    "tn_1103_1104": (["2026-11-03", "2026-11-04"], ["OHX", "HUN", "MEG", "PAH", "FFC", "MRX", "LZK", "JAN"]),
    "ne_1106": (["2026-11-06"], ["BOX", "OKX", "PHI", "ALY", "GYX", "BTV", "CAR"]),
}


def get(pil, s, e):
    r = requests.get(URL, params=dict(pil=pil, sdate=f"{s:%Y-%m-%dT%H:%M}Z", edate=f"{e:%Y-%m-%dT%H:%M}Z",
                                      limit=9999, fmt="text", order="asc"), timeout=300)
    r.raise_for_status()
    return r.text


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for case, (vals, wfos) in CASES.items():
        d = OUT / case
        d.mkdir(exist_ok=True)
        v0 = dt.datetime.strptime(vals[0], "%Y-%m-%d")
        v1 = dt.datetime.strptime(vals[-1], "%Y-%m-%d")
        s, e = v0 - dt.timedelta(days=2), v1 + dt.timedelta(days=1, hours=14)
        for pil in ["QPFERD", "FFGMPD"] + [f"AFD{w}" for w in wfos]:
            txt = get(pil, s, e)
            (d / f"{pil}.txt").write_text(txt, encoding="utf-8")
            print(case, pil, len(txt), "chars", txt.count("\x01") or txt.count("$$"), "products", flush=True)


if __name__ == "__main__":
    main()
