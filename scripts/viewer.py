"""Bare-bones local viewer: every model version's Days 1-5 for each 00Z init, at WPC's internal levels.
    python -m scripts.viewer            -> output/viewer/index.html (open in a browser; local only)
Maps are re-rendered from the saved probability grids into output/viewer/<init>/ (cached; source files untouched).
"""
import datetime as dt
import json
import re

import numpy as np

from ero import config as C, grid, plot

OUT = C.OUTPUT / "viewer"
LIVE, RERUN, V14P = C.OUTPUT / "live", C.OUTPUT / "v12_rerun", C.OUTPUT / "v14_preview"


def sources(s, day):
    """(version label, npz path, key) candidates for one init/day, first existing path wins per version."""
    return [
        ("v1.0 (Days 4-5: d15 model)", [LIVE / s / f"day{day}.npz"], "prob"),
        ("v1.1", [LIVE / s / f"day{day}.npz"], "prob_v11"),
        ("v1.2 (live)", [LIVE / s / f"day{day}_v12.npz", RERUN / s / f"day{day}_v12.npz"], "prob"),
        ("v1.2 12Z (informal)", [RERUN / f"{s}_12z" / f"day{day}_v12.npz"], "prob"),
        ("v1.4c (experimental)", [LIVE / s / f"day{day}_v14.npz", V14P / s / f"day{day}.npz"], "prob"),
    ]


def inits():
    names = set()
    for base in (LIVE, RERUN, V14P):
        if base.exists():
            names |= {p.name[:8] for p in base.iterdir() if p.is_dir() and re.fullmatch(r"\d{8}(_12z)?", p.name)}
    return sorted(names, reverse=True)


def render(s, L):
    init = dt.datetime.strptime(s, "%Y%m%d")
    rows = {}
    for day in (1, 2, 3, 4, 5):
        for label, paths, key in sources(s, day):
            src = next((p for p in paths if p.exists()), None)
            if src is None:
                continue
            with np.load(src) as z:
                if key not in z:
                    continue
                prob = z[key]
            tag = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
            png = OUT / s / f"{tag}_day{day}.png"
            if not png.exists() or png.stat().st_mtime < src.stat().st_mtime:
                png.parent.mkdir(parents=True, exist_ok=True)
                v = init + dt.timedelta(days=day - 1)
                note = "" if src.parent.parent == LIVE else " [re-run]"
                plot.ero_map(np.where(L, prob, 0), f"{label}{note} Day {day}: 12Z {v:%a %b %d} - 12Z "
                             f"{v + dt.timedelta(days=1):%a %b %d}", png, internal=True)
            rows.setdefault(label, {})[day] = dict(png=f"{s}/{png.name}",
                                                  max=round(float(prob[L].max()) * 100))
    return rows


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>ML ERO viewer</title>
<style>
body{font:14px system-ui,sans-serif;margin:16px;background:#fff;color:#222}
table{border-collapse:collapse}td,th{padding:4px;vertical-align:top;text-align:center}
th.v{text-align:left;white-space:nowrap}img{width:300px;cursor:zoom-in;border:1px solid #ddd}
#big{position:fixed;inset:0;background:rgba(0,0,0,.85);display:none;align-items:center;justify-content:center}
#big img{width:auto;max-width:95vw;max-height:95vh;cursor:zoom-out}.m{color:#666;font-size:12px}
</style></head><body>
<b>ML ERO viewer</b> &nbsp; init (00Z): <select id="sel"></select>
<span class="m"> &nbsp; internal levels 5/15/25/40/55/70% &middot; v1.2 is the first guess; others experimental &middot;
built BUILT</span>
<div id="grid"></div><div id="big" onclick="this.style.display='none'"><img id="bigimg"></div>
<script>
const D = DATA;
const V = VERS;
const sel = document.getElementById('sel');
Object.keys(D).sort().reverse().forEach(s => sel.add(new Option(s.slice(0,4)+'-'+s.slice(4,6)+'-'+s.slice(6), s)));
function show(s){
  let h = '<table><tr><th></th>' + [1,2,3,4,5].map(d => '<th>Day '+d+'</th>').join('') + '</tr>';
  for (const v of V) { const days = D[s][v]; if (!days) continue;
    h += '<tr><th class="v">'+v+'</th>';
    for (const d of [1,2,3,4,5]) { const c = days[d];
      h += c ? '<td><img src="'+c.png+'" onclick="big(this.src)"><div class="m">max '+c.max+'%</div></td>' : '<td class="m">—</td>'; }
    h += '</tr>';
  }
  document.getElementById('grid').innerHTML = h + '</table>';
}
function big(src){ document.getElementById('bigimg').src = src; document.getElementById('big').style.display = 'flex'; }
sel.onchange = () => show(sel.value); if (sel.options.length) show(sel.value);
</script></body></html>"""


def main(n=7):
    L = grid.land_mask()
    data = {}
    for s in inits()[:n]:
        rows = render(s, L)
        if rows:
            data[s] = rows
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%MZ")
    (OUT / "index.html").write_text(PAGE.replace("DATA", json.dumps(data)).replace("VERS", json.dumps([v for v, _, _ in sources("", 1)])).replace("BUILT", stamp), encoding="utf-8")
    print(f"viewer: {len(data)} inits -> {OUT / 'index.html'}")
    return data


if __name__ == "__main__":
    main()
