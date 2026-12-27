"""Section 317, reading only: how soon after the heavy rain the California flood reports came, by office and label (hourly Stage IV, valid 2024-10-12 to 2026-10-31, October to May).
    PYTHONPATH=. python -m scripts.s317b_timing        prints only; the table by office stays local"""
import sys, numpy as np, pandas as pd, datetime as dt
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
R=Path("data/raw/stage4_01h")
def rd(a):
    t,ij=a; p=R/f"{t:%Y}"/f"{t:%m}"/f"ST4.{t:%Y%m%d%H}.01h.grib"
    if not p.exists(): return t,None
    import eccodes as e
    with open(p,"rb") as f:
        h=e.codes_grib_new_from_file(f); v=e.codes_get_array(h,"values"); m=e.codes_get(h,"missingValue"); nx,ny=e.codes_get(h,"Nx"),e.codes_get(h,"Ny"); e.codes_release(h)
    g=np.where((v==m)|(v>500)|(v<0),0,v).reshape(ny,nx)
    return t,np.array([g[max(i-1,0):i+2,max(j-1,0):j+2].max() for i,j in ij],np.float32)
if __name__=="__main__":
    import eccodes as e
    from scipy.spatial import cKDTree
    r=pd.read_parquet("data/processed/iem_lsr_reports.parquet"); m=r.eroday//100%100
    r=r[r.wfo.isin(["MTR","STO","EKA","HNX","LOX","SGX"])&r.cause.isin(["flash_rain","flood_rain","flood_lowrain"])&r.typetext.isin(["FLOOD","FLASH FLOOD"])&~m.isin([6,7,8,9])&(r.eroday>=20241012)&(r.eroday<=20261031)].reset_index(drop=True)
    with open(R/"2025"/"01"/"ST4.2025010100.01h.grib","rb") as f:
        h=e.codes_grib_new_from_file(f); la,lo=e.codes_get_array(h,"latitudes"),e.codes_get_array(h,"longitudes"); nx=e.codes_get(h,"Nx")
    lo=np.where(lo>180,lo-360,lo); k=np.where((lo<-113)&(la>31)&(la<43))[0]
    q=k[cKDTree(np.column_stack([la[k],lo[k]*.8])).query(np.column_stack([r.lat,r.lon*.8]))[1]]; ij=np.column_stack([q//nx,q%nx])
    T=pd.to_datetime(r.valid).dt.tz_localize(None).dt.ceil("h"); need={}
    for n,t in enumerate(T):
        for b in range(24): need.setdefault(t.to_pydatetime()-dt.timedelta(hours=b),[]).append((n,b))
    H=np.full((len(r),24),np.nan,np.float32); print(len(r),"reports,",len(need),"hours",flush=True)
    with ProcessPoolExecutor(5) as ex:
        for t,v in ex.map(rd,[(t,[tuple(ij[n]) for n,_ in L]) for t,L in need.items()],chunksize=16):
            if v is not None:
                for (n,b),x in zip(need[t],v): H[n,b]=x
    np.savez("data/processed/s307/s315_hours.npz",H=H,wfo=r.wfo.to_numpy(str),y=(r.typetext=="FLASH FLOOD").to_numpy(),sev=r.sev.to_numpy(),day=r.eroday.to_numpy())
    H=np.nan_to_num(H)/25.4; pk=H[:,:7].max(1); since=np.argmax(H[:,:7],1); s3=np.max([H[:,b:b+3].sum(1) for b in range(5)],0); s24=H.sum(1)
    def L(n,q): 
        if q.sum()>=12: print(f"{n:22s} {q.sum():5d} reports, {len(np.unique(r.eroday[q])):3d} days | wettest hour in the 6 h before: median {np.median(pk[q]):.2f} in, >=.25 {np.mean(pk[q]>=.25):.0%}, >=.5 {np.mean(pk[q]>=.5):.0%} | wettest 3 h {np.median(s3[q]):.2f} | hours since the peak {np.median(since[q]):.0f} | 24 h {np.median(s24[q]):.1f} | share of the 24 h that fell in the last 6 h {np.median(H[q,:7].sum(1)/np.maximum(s24[q],.05)):.0%}")
    w=r.wfo.to_numpy(); y=(r.typetext=="FLASH FLOOD").to_numpy(); sv=r.sev.to_numpy()>=1
    for o in ("MTR","STO","EKA","HNX","LOX","SGX"):
        L(o+" flood",(w==o)&~y); L(o+" flash flood",(w==o)&y); L(o+" flood, serious",(w==o)&~y&sv)
