"""Section 314, reading only: which part of the observed flooding (UFVS) makes the flood rate inside the categories so high on the West Coast, October-May?
    python -m scripts.s314_flood_parts > output/s314.txt        (WPC and our maps, by region; UFVS layers since 2024-10)"""
import os
os.environ["V2A_TAG"]="2run"; os.environ["S251_DIR"]="s251d"
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import datetime as dt, numpy as np
from ero import ufvs, config as C, grid
S=C.PROCESSED/"s307"; L=grid.land_mask(); LAY=("ST4gFFG","ST4gARI","LSRREG","USGS")
def one(v):
    d=dt.date(v//10000,v//100%100,v%100)
    if not (ufvs.RAW_DIR/f"ST4gFFG_{v}.geojson").exists(): return v,None
    o=[]
    for l in LAY:
        try: g=ufvs._rasterize_day(d,[l])
        except Exception: g=None
        o.append(np.zeros(L.shape,bool) if g is None else np.asarray(g)>0)
    return v,np.array(o)
if __name__=="__main__":
    from scripts import score_record as R
    from scripts.s200_score import truth
    from scripts.s253_ne_moderates import full_truth
    U,_,W=truth(); P=full_truth(); w=np.load(C.PROCESSED/"wpc_ero_d15.npz")
    X={(int(v),int(d)):c for v,d,c in zip(w["valid"],w["day"],w["cat"])}
    try:
        O,X2=R.maps(); X.update({k:c for k,c in X2.items() if k[0]>=R.LIVE})
    except Exception as e: print("live maps",e); O={}
    vs=sorted(v for v in U if v//100%100 not in (6,7,8,9) and v>=20240701)
    f=S/"s314_parts.npz"
    if f.exists(): z=np.load(f); D=dict(zip(z["v"].tolist(),z["g"]))
    else:
        with ProcessPoolExecutor(4) as ex: D={v:g for v,g in ex.map(one,vs,chunksize=8) if g is not None}
        np.savez_compressed(f,v=np.array(list(D)),g=np.array(list(D.values())))
    a=R.pieces(); ok=[v for v in vs if v in D and v in P]
    print("days",len(ok),ok[0],ok[-1])
    regs=[("California",a==0),("Oregon and Washington",a==1)]+[(n[0],a==i+1) for i,n in enumerate(R.REGIONS) if i]
    def tab(name,M,ds=(1,2,3)):
        print("\n"+name+"\n  region, category: boxes, days | any UFVS | rain>FFG, rain>5-yr, reports+gauges | only FFG | only gauges/reports | warning | PP MRGL+, SLGT+, MDT+")
        for n,m in regs:
            for c,cn in ((1,"Marginal"),(2,"Slight"),(3,"Moderate+")):
                T=np.zeros(10); dd=set(); k=0
                for v in ok:
                    for d in ds:
                        if (v,d) not in M: continue
                        q=np.nan_to_num(np.asarray(M[v,d],float)); q=np.minimum(q,3) if M is X else np.minimum(R.T.cats(q),3)
                        b=(q==c)&m&L
                        if not b.any(): continue
                        k+=b.sum(); dd.add(v); g=D[v]; u=U[v]; rain=g[0]|g[1]; rep=g[2]|g[3]
                        T+=[(u&b).sum(),(g[0]&u&b).sum(),(g[1]&b).sum(),(rep&b).sum(),(g[0]&u&~g[1]&~rep&b).sum(),(rep&~(rain&u)&b).sum(),((W[v]&b).sum() if v in W else 0)]+[((P[v]>=j)&b).sum() for j in (1,2,3)]
                if k>=60: print(f"  {n:22s} {cn:9s} {k:6d} {len(dd):4d} | "+" ".join(f"{100*t/k:4.0f}" for t in T))
    tab("WPC, Days 1-3, October-May",X); tab("First guess, Days 1-3",O)
    print("\nCalifornia, Slight or higher from WPC on Day 1: days",[v for v in ok if (v,1) in X and ((X[v,1]>=2)&(X[v,1]<5)&(a==0)).any()])
