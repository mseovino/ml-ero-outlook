"""Digest the fetched discussions (scripts/fetch_discussions.py) into flood-relevant excerpts per case, for local
reading only (data/raw/discussions/<case>/digest.txt; git-ignored, never published or reproduced in the repo).
    python -m scripts.digest_discussions
"""
import re

from ero import config as C

D = C.RAW / "discussions"
KEY = re.compile(r"flood|flash|rainfall rate|rates?\b|in/hr|inch(es)? per hour|training|train\b|backbuild|back-build|"
                 r"storm motion|progressive|fast[- ]moving|slow[- ]moving|stationary|soil|antecedent|dry|drought|FFG|"
                 r"guidance|excessive|ERO|marginal|slight|moderate risk|HREF|REFS|HRRR|CAM|PW|precipitable|instability|"
                 r"CAPE|urban|burn scar|terrain|upslope|runoff|totals?\b", re.I)
REGION = {
    "sierra_nv_az_1031": r"California|Sierra|Nevada|Great Basin|Southwest|Arizona|Mogollon|Las Vegas",
    "gulf_1031": r"Gulf|Louisiana|Mississippi|Lower Mississippi",
    "sw_fl_1101": r"Southwest|Four Corners|Colorado|San Juan|Arizona|Mogollon|Florida",
    "plains_1102": r"Plains|Kansas|Missouri|Oklahoma|Dakota|Minnesota|Upper Midwest|Florida|Ozarks",
    "tn_1103_1104": r"Tennessee|Ohio Valley|Mid-South|Appalachian|Kentucky|Georgia|Mississippi|Alabama|Arkansas",
    "ne_1106": r"Northeast|New England|Mid-Atlantic|New Jersey|Long Island|Massachusetts|Connecticut|Rhode Island",
}


def products(txt):
    return [p for p in re.split(r"\n(?=\d{3}\s*\n[A-Z]{4}\d{2} [A-Z]{4} \d{6})|\x01", txt) if p.strip()]


def header_time(p):
    m = re.search(r"^[A-Z]{4}\d{2} [A-Z]{4} (\d{6})", p, re.M)
    return m.group(1) if m else "??????"


def paras(p):
    return [x.strip() for x in re.split(r"\n\s*\n", p) if x.strip()]


def main():
    for case in sorted(x.name for x in D.iterdir() if x.is_dir()):
        out = []
        for f in sorted((D / case).glob("*.txt")):
            if f.name == "digest.txt":
                continue
            pil = f.stem
            for p in products(f.read_text(encoding="utf-8", errors="replace")):
                t = header_time(p)
                keep = []
                if pil == "QPFERD":
                    for q in paras(p):
                        if re.search(REGION[case], q) and KEY.search(q) and len(q) > 120:
                            keep.append(q)
                elif pil == "FFGMPD":
                    a = re.search(r"Areas affected\.\.\.(.+?)\n", p)
                    if a and re.search(REGION[case], p):
                        keep += [f"AREA: {a.group(1).strip()}"] + [q for q in paras(p) if q.startswith("Summary") or q.startswith("Discussion")][:2]
                else:
                    hy = re.search(r"\.HYDROLOGY.*?(?=\n\.[A-Z]|\n&&|\Z)", p, re.S)
                    if hy:
                        keep.append(hy.group(0))
                    for q in paras(p):
                        if re.search(r"flood|flash|training|rates?\b|antecedent|soil|storm motion|progressive|FFG|"
                                     r"excessive|in/hr|per hour", q, re.I) and (not hy or q not in hy.group(0)):
                            keep.append(q)
                if keep:
                    out.append(f"\n##### {pil} {t}\n" + "\n\n".join(dict.fromkeys(keep))[:6000])
        (D / case / "digest.txt").write_text("".join(out), encoding="utf-8")
        print(case, sum(len(x) for x in out), "chars", len(out), "products kept")


if __name__ == "__main__":
    main()
