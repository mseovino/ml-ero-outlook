"""Section 186 follow-up (exploratory): East cool-season MDT cells and PP hits by region and lead (VALIDATION.md 186).
    PYTHONPATH=. python scripts/s186b_mdt_by_region.py SITE_JSON_DIR   (prints only)"""
import sys,json,glob,os,base64,numpy as np
sys.path.insert(0,'.')
from ero import config as C
from scripts import impact_overlay as IO, s114_scorecard as S
from scripts.s115_overlay import to_grids
from scripts.s164_two_tier import init_of
from scripts.s178_refit_below_mdt import chain,regime
from scripts.s182_mdt_source import unremap
from scripts.s115g_rules import aifs_grids
from scripts.s115i_sev import sev_grids
from scripts.s124_pp import L,pp_backtest
from scripts.s133_d45 import shadow
M=json.loads((C.ROOT/"models"/"impact_overlay.json").read_text()); M["rules"].pop("guard_R",None); REG=S.regions(); COOL=(10,11,12,1,2,3,4,5)
ML={k:g for k,g in S.ml_grids().items() if 20250702<=k[0]<=20260930 and k[0]//100%100 in COOL and k[1]<=5}
z=np.load(C.PROCESSED/"s157_preds.npz"); k0=np.isin(z["v"]//100%100,COOL); rw={"v":z["v"][k0],"d":z["d"][k0],"cell":z["cell"][k0]}
GC,G1=to_grids(rw,z["C0"][k0],ML),to_grids(rw,z["C1"][k0],ML); keys=sorted(k for k in ML if k in GC)
PP=pp_backtest({k[0] for k in keys}); keys=[k for k in keys if k[0] in PP]; AI,SV=aifs_grids([k for k in keys if k[1]<=3]),sev_grids()
rec=[]; todaytab={}
def add(s,v,d,f,cal,pp):
    for r in ("NE","SE","MDWST"):
        m=L&(REG==r)&(np.nan_to_num(f)>=.4); q=m&(np.nan_to_num(cal)>=.4-1e-6)
        if pp is None: todaytab[(d,r)]=(int(m.sum()),int(q.sum())); continue
        o=int(((pp>=3)&L&(REG==r)).sum())
        if m.any() or o: rec.append((s,v,d,r,int(m.sum()),int((m&(pp>=3)).sum()),int((m&(pp>=2)).sum()),int(q.sum()),int((q&(pp>=3)).sum()),o))
for k in keys:
    v,d=k; c0=GC[k]
    if d>=4: f,h=shadow(c0,ML[k],None,None,d,M),c0
    else:
        t=IO.day_rules(M,d)[0]; h=np.where(np.isfinite(c0)&(c0>=t),c0,np.minimum(G1[k],t-1e-6)); f=chain(h,ML[k],AI.get(k),SV.get(k),d,M,regime(init_of(*k),d,L))
    add("B",v,d,f,h,np.asarray(PP[v]))
u8=lambda g:np.frombuffer(base64.b64decode(g),np.uint8).reshape(53,119); runs=[json.load(open(f)) for f in sorted(glob.glob(sys.argv[1]+"/2026*.json"))]; PL={}
for J in runs:
    for dd in J["days"].values():
        if dd.get("pp",{}).get("grid"): x=u8(dd["pp"]["grid"]); PL[int(dd["valid"].replace("-",""))]=np.where(x==255,0,x).astype(int)
for J in runs:
    if J["init"]<"20261014": continue
    for dk,dd in J["days"].items():
        d=int(dk); v=int(dd["valid"].replace("-",""))
        if "fg_imp_pre" not in dd["fields"]: continue
        g=lambda n:(lambda a:np.where(a==255,np.nan,a*J["specs"][n]["s"]+J["specs"][n]["o"]))(u8(dd["fields"][n]["grid"]).astype(float))
        f,pre=g("fg_imp"),g("fg_imp_pre"); cal=unremap(pre,IO.day_rules(M,d)[0])
        if J["init"]=="20261221": add("T",v,d,f,cal,None)
        if v in PL: add("L",v,d,f,cal,PL[v])
print("region lead: src | grids w/ MDT, days, cells, hits, SLGT+ under | no-remap cells, hits | PP MDT cells (all leads)")
for r in ("NE","SE","MDWST"):
    for lg,ds in (("D1-2",(1,2)),("D3",(3,)),("D4-5",(4,5))):
        for s in "BL":
            q=[x for x in rec if x[0]==s and x[2] in ds and x[3]==r]; w=[x for x in q if x[4]]
            print(f"{r:5s} {lg:5s} {s} | {len(w):2d} grids {len({x[1] for x in w}):2d} days {sum(x[4] for x in w):4d} cells {sum(x[5] for x in w):3d} hits, SLGT+ {sum(x[6] for x in w):3d} | {sum(x[7] for x in w):4d}, {sum(x[8] for x in w):3d} | {sum(x[9] for x in q)}")
print("NE grids with MDT:"); [print("  ",x) for x in rec if x[3]=="NE" and x[4]]
print("NE PP MDT days:",sorted({(x[0],x[1],x[9]) for x in rec if x[3]=="NE" and x[9]}))
print("today (MDT now, without remap):",{k:v for k,v in todaytab.items() if k[0]>=3})
