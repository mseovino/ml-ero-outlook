# EXPLORATORY: bias and skill of the live chain by region x lead x season. argv: scratch, leads
import sys,json,numpy as np; sys.path.insert(0,"."); D,LD=sys.argv[1],tuple(map(int,sys.argv[2]))
from ero import config as C; from scripts import impact_overlay as IO, s114_scorecard as S; from scripts.s115_overlay import to_grids; from scripts.s164_two_tier import init_of; from scripts.s178_refit_below_mdt import chain,regime; from scripts.s124_pp import L,pp_backtest; from scripts.s133_d45 import shadow; from scripts.s115g_rules import aifs_grids; from scripts.s115i_sev import sev_grids
model=json.loads(IO.MODEL.read_text()); model["rules"].pop("guard_R",None); ML,REG=S.ml_grids(),S.regions(); z=np.load(C.PROCESSED/"s157_preds.npz"); r={"v":z["v"],"d":z["d"],"cell":z["cell"]}; GC=to_grids(r,z["C0"],ML); G1=to_grids(r,z["C1"],ML)
ks=sorted(k for k in ML if 20250702<=k[0]<=20260930 and k[1] in LD and k in GC); P=pp_backtest({k[0] for k in ks}); ks=[k for k in ks if k[0] in P]; AI=aifs_grids([k for k in ks if k[1]<=3]) if min(LD)<=3 else {}; SV=sev_grids() if min(LD)<=3 else {}
o={}
for k in ks:
    d=k[1]
    if d>=4: f=shadow(GC[k],ML[k],None,None,d,model)
    else:
        t=IO.day_rules(model,d)[0]; c0=GC[k]; h=np.where(np.isfinite(c0)&(c0>=t),c0,np.minimum(G1[k],t-1e-6)) if d in model["rules"].get("H1_days",[]) else c0; f=chain(h,ML[k],AI.get(k),SV.get(k),d,model,regime(init_of(*k),d,L))
    o[f"f_{k[0]}_{d}"]=np.nan_to_num(f).astype(np.float32); o[f"pp_{k[0]}"]=np.where(np.asarray(P[k[0]])>4,0,P[k[0]]).astype(np.uint8)
np.savez_compressed(f"{D}/live_{sys.argv[2]}.npz",reg=np.asarray(REG).astype(str),land=L,**o); print(LD,len(ks),"saved")
