"""Section 224b (exploratory, after 224): REFS from the wrong day as a control, and REFS on top of the 223 Southeast factors.
    V2A_TAG=2run python -m scripts.s224b_checks"""
import numpy as np

from ero import config as C
from scripts import s224_midday_last as M
from scripts.s222_last import score
from scripts.s223_small_slights import wide

out = []


class Swap:
    """The REFS fields with each day given the field of the day n later in the same season."""
    def __init__(self, V, d, n):
        self.files, self.m = M.R.files, {}
        for s in ([v for v in V if v < 20261001], [v for v in V if v > 20261001]):
            self.m.update({f"F{d}_{v}": f"F{d}_{s[(i + n) % len(s)]}" for i, v in enumerate(s)})

    def __getitem__(self, k):
        return M.R[self.m.get(k, k)]


keep = lambda o: [x for x in o if x.startswith("Z2") or x.startswith("   P")][-4:]
for d, G in M.GS.items():
    for n in (5, 11, 17):
        o = []
        score(G, Swap(sorted(G), d, n), M.P, M.W, d, o)
        out += [f"-- Day {d}, REFS from {n} days later (control)", keep(o)[0], keep(o)[-1]]
    o, w = [], {v: (wide(g, d) if v > 20261001 else g) for v, g in G.items()}
    score(w, M.R, M.P, M.W, d, o)
    out += [f"-- Day {d}, live with the Southeast factors -> the same with REFS last", *keep(o)]
print("\n".join(out))
(C.OUTPUT / "s224b.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
