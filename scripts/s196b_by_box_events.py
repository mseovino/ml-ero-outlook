"""Section 196, exploratory: the Days 4-5 raise by box, day by day. python -m scripts.s196b_by_box_events DIR"""
import sys,numpy as np; sys.path.insert(0,".")
from scripts.s193_slight_line import load,COOL,csi
from scripts.s194_ufvs_events import ufvs_this_season,ST
from scripts.s196_southwest_raise import nc
from scipy import ndimage as ndi
D=sys.argv[1]; F,P,F2,P2,REG=load(D); W=REG["Pacific rest"]|REG["WEST other"]; i,j=np.indices(W.shape); lat,lon=50-.5*i,-125+.5*j
B={"N CA / S OR":W&(lon<=-119)&(lat>=37.5),"  S OR only (>=42N)":W&(lon<=-119)&(lat>=42),"  N CA only (<42N)":W&(lon<=-119)&(lat>=37.5)&(lat<42),"S CA":W&(lon<=-114.5)&(lat<37.5),"AZ/NM":W&(lon>-114.5)&(lat<37)}
q=np.load("data/processed/s188_preds.npz"); U={}
for v in np.unique(q["v"]):
    s=q["v"]==v; g=np.full(W.size,np.nan); g[q["cell"][s]]=q["yo"][s]; U[int(v)]=g.reshape(W.shape)
for lab,f,p,u in(("last season",{k:v for k,v in F.items() if k[0]//100%100 in COOL},P,U),("this season",F2,P2,ufvs_this_season(D))):
    ks=sorted(k for k in f if k[1] in(4,5)); print(lab)
    for r,R in B.items():
        T,ev,uf={},{},{}
        for k in ks:
            g=f[k]; y=(p[k[0]]>=2)&(p[k[0]]<=4)&R; a=(g>=.15)&R; b=(np.where((g>=.05)&(g<.4),np.clip(g*1.5,.05,.39),g)>=.15)&R; T.setdefault(k[0],np.zeros((2,3))); T[k[0]]+=[[(x&y).sum(),x.sum(),y.sum()] for x in(a,b)]
            nw=b&~a
            if nw.sum(): e=ev.setdefault(k[0],[0,0]); e[0]+=int(nw.sum()); e[1]+=int((nw&y).sum()); uf.setdefault(k[0],[]).extend(u[k[0]][nw] if k[0] in u else [])
            if max(a.sum(),b.sum(),y.sum())>=8: Y=ndi.binary_dilation(y,ST,2); T.setdefault(("n",k[0]),[]).append(nc(b,y,Y)-nc(a,y,Y))
        dv=[np.mean(v) for k,v in T.items() if isinstance(k,tuple)]; X=np.stack([v for k,v in T.items() if not isinstance(k,tuple)]); lo=[]
        for sd in(0,1):
            g=np.random.default_rng(sd); z=np.stack([X[g.integers(0,len(X),len(X))].sum(0) for _ in range(3000)]); c=csi(z); lo.append(np.percentile(c[:,1]-c[:,0],2.5))
        c=csi(X.sum(0)); print(f"  {r:20s} CSI {c[0]:.3f}->{c[1]:.3f} bound {min(lo):+.3f}; days better {sum(x>1e-9 for x in dv)} worse {sum(x<-1e-9 for x in dv)}; days with added cells {len(ev)}: "+" ".join(f"{k}:{e[0]}/{e[1]}/{np.nanmean(uf[k]) if len(uf[k]) else np.nan:.0%}" for k,e in sorted(ev.items(),key=lambda x:-x[1][0])[:7]))
print("(date: added / on PP Slight+ / UFVS)")
