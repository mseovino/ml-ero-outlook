"""Section 291b, information: how often the trimmed, the kept and the undrawn boxes verify, flood and are warned (needs `s291_marginal_edges card` first).
    V2A_TAG=2run python -m scripts.s291_edge_rates"""
import json
import os

os.environ.setdefault("V2A_TAG","2run")
import numpy as np
from ero import config as C
from scripts.s200_score import L, truth
from scripts.s253_ne_moderates import full_truth
from scripts.s283_five_years import own, warm, E
from scripts.s289_places import june
from scripts.s291_marginal_edges import trim, group, PASSED
B=json.loads((C.PROCESSED/"s291_bars.json").read_text()); P=full_truth(); _,UR,W=truth()
def row(name,G,sea,an,days):
    a=group(sea,an); s=np.zeros((4,4))
    for (v,d),g in G.items():
        if d not in days or v not in P or v not in UR or v not in W: continue
        x=trim(g,d,v,B,only=an); T=[P[v][L]>=1,UR[v][L].astype(bool),W[v][L].astype(bool)]
        lift=(g>=.05-E)&(g<.0502); cut=lift&(x<.05-E)
        for i,m in enumerate((cut,lift&~cut,(g>=.0502)&(g<.15-E),(g<.05-E)&(g>=.015))):
            m=m&a; s[i]+=[m.sum(),*[(m&t).sum() for t in T]]
    print(f"{name:34s}"+" | ".join(f"{n} {int(r[0])}: PP {r[1]/r[0]:.0%} flood {r[2]/r[0]:.1%} warned {r[3]/r[0]:.1%}" for n,r in zip(("trimmed","lifted kept","other MRGL","not drawn .015-.05"),s)))
cool={(v,d):g for d in (1,2,3) for v,g in own(d).items() if not warm(v)}; hot=june((1,2,3))
row("Oct-May Midwest D1-2",cool,"Oct-May","MDWST",(1,2))
for (sea,an),k in PASSED.items():
    if sea=="Jun-Sep":
        row(f"Jun-Sep {an} D1-2",hot,sea,an,(1,2))
        if k[1]<1: row(f"Jun-Sep {an} D3",hot,sea,an,(3,))
