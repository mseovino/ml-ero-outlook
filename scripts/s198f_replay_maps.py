"""Section 198 (f): before / after maps for replay cases picked by rule: best and worst change in Slight+ score, and the largest change in the East.
    V2A_TAG=2run python -m scripts.s198f_replay_maps OUT.png"""
import datetime as dt
import sys

import cartopy.crs as ccrs
import cartopy.feature as cf
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

from ero import grid
from scripts.s198e_replay_check import BOX, L, PP, rows, D

inits = [(p.name, d) for p in sorted((D / "replay" / "B3").iterdir()) for d in range(1, 6)]
net, east = [], []
for (s, d), (v, _, a, b) in zip(inits, rows):
    t = PP[v] >= 2
    f = lambda g: ((g >= 2) & t & L).sum() - ((g >= 2) & ~t & L).sum()
    net.append(f(b) - f(a))
    E = BOX["NE"] | BOX["SE"] | BOX["MDWST"]
    east.append((((a >= 2) != (b >= 2)) & E).sum())
pick = [("Best", int(np.argmax(net))), ("Worst", int(np.argmin(net))), ("Largest East change", int(np.argmax(east)))]
print([(n, inits[i], int(net[i]), int(east[i])) for n, i in pick])
cm, nm = ListedColormap(["#ffffff", "#7fce7f", "#ffe34d", "#ff5a5a", "#ff66ff"]), BoundaryNorm(np.arange(-.5, 5), 5)
fig, ax = plt.subplots(3, 3, figsize=(15, 10), subplot_kw=dict(projection=ccrs.LambertConformal(-96, 38)))
for r, (n, i) in enumerate(pick):
    s, d = inits[i]
    v, _, a, b = rows[i]
    vd = dt.datetime.strptime(str(v), "%Y%m%d")
    for c, (t, g) in enumerate(((f"{n}: LIVE model, Day {d}", a), (f"NEW model, Day {d}", b), ("What happened (PP v5.3)", np.where(L, PP[v], 0)))):
        x = ax[r, c]
        x.set_extent([-124, -67, 24.5, 49.5])
        x.pcolormesh(grid.LON2D, grid.LAT2D, g, cmap=cm, norm=nm, transform=ccrs.PlateCarree(), shading="nearest")
        x.add_feature(cf.STATES, lw=.4, edgecolor="#555555")
        x.coastlines(lw=.6)
        x.set_title(f"{t}\n12Z {vd:%b %d} - 12Z {vd + dt.timedelta(days=1):%b %d}", fontsize=11)
fig.legend([plt.Rectangle((0, 0), 1, 1, fc=cm(k)) for k in (1, 2, 3, 4)], ["Marginal", "Slight", "Moderate", "High"], loc="lower center", ncol=4, fontsize=12, frameon=False)
fig.subplots_adjust(left=.01, right=.99, top=.95, bottom=.05, wspace=.03, hspace=.15)
fig.savefig(sys.argv[1], dpi=90)
