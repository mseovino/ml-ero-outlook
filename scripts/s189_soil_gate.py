"""Section 189: does wet ground separate low-CAPE East cool-season PP MDT cases? GEFSv12 reforecast control, Day 3, 2007-2019, vs PP v5-hist.
    python -m scripts.s189_soil_gate pull    -> data/processed/s189_refcst/<yyyymm>.npz (resumable)
    python -m scripts.s189_soil_gate         -> scores (output/s189_soil_gate.txt when redirected)
The live rule is scripts/east_cool.py (gate)."""
import sys


def pull():
    import os,re,time,sys,requests,numpy as np,eccodes as ec,datetime as dt
    from concurrent.futures import ThreadPoolExecutor as T
    OUT="data/processed/s189_refcst"; os.makedirs(OUT,exist_ok=True); PV=set(map(int,np.load("data/processed/pp_v5hist.npz")["dates"]))
    s=requests.Session(); s.mount("https://",requests.adapters.HTTPAdapter(pool_maxsize=64,max_retries=3)); s.headers["User-Agent"]="ero-briefing-client"
    lat=50-.5*np.arange(53); lon=-125+.5*np.arange(119); ij=np.ix_(np.round((90-lat)/.25).astype(int),np.round((lon%360)/.25).astype(int))
    def job(a):
        for t in range(5):
            r=job1(a)
            if r[1] is not None: return r
            time.sleep(2*(t+1))
        return r
    def job1(a):
        v,n=a; i=(v-dt.timedelta(2)).strftime("%Y%m%d")+"00"; u=f"https://noaa-gefs-retrospective.s3.amazonaws.com/GEFSv12/reforecast/{i[:4]}/{i}/c00/Days%3A1-10/{n}_{i}_c00.grib2"; o=[]
        want={"apcp_sfc":[f"{f-6}-{f} hour acc" for f in(66,72,78,84)],"cape_sfc":[f":{f} hour fcst" for f in(60,66,72,78,84)],"soilw_bgrnd":[":SOILW:0-0.1 m below ground:60 hour fcst"]}[n]
        try:
            r=s.get(u+".idx",timeout=25)
            if not r.ok: return a,None
            L=r.text.splitlines()
            for w in want:
                k=next(k for k,l in enumerate(L) if w in l); e=str(int(L[k+1].split(":")[1])-1) if k+1<len(L) else ""
                q=s.get(u,headers={"Range":f"bytes={L[k].split(':')[1]}-{e}"},timeout=40)
                if q.status_code!=206: return a,None
                o.append(q.content)
            return a,o
        except Exception: return a,None
    def grid(b):
        g=ec.codes_new_from_message(b); ec.codes_set(g,"missingValue",-9e9); x=ec.codes_get_values(g).reshape(721,1440)[ij]; ec.codes_release(g); return np.where(x<-1e9,np.nan,x)
    import json
    m=json.load(open("models/impact_overlay.json")); E=~np.isin(np.array(m["cell_region"],object).reshape(m["grid"]).astype(str),("Pacific","WEST other",""))
    D=[dt.date(2007,1,1)+dt.timedelta(k) for k in range(4748)]; D=[x for x in D if x.month in(10,11,12,1,2,3,4,5) and int(x.strftime("%Y%m%d")) in PV]; months=sorted({x.strftime("%Y%m") for x in D})
    with T(20) as ex:
        for mo in months:
            if os.path.exists(f"{OUT}/{mo}.npz"): continue
            A={}; miss=[0]
            dd=[x for x in D if x.strftime("%Y%m")==mo]
            def take(jobs):
                for (v,n),o in ex.map(job,jobs):
                    if o is None: miss[0]+=1; continue
                    g=[grid(b) for b in o]; A[f"{v:%Y%m%d}_{n[:4]}"]=sum(g) if n[0]=="a" else np.fmax.reduce(g)
            take([(x,n) for x in dd for n in("apcp_sfc","soilw_bgrnd")])
            take([(x,"cape_sfc") for x in dd if f"{x:%Y%m%d}_apcp" in A and (A[f"{x:%Y%m%d}_apcp"][E]>=25.4).any()])
            if miss[0]==0: np.savez_compressed(f"{OUT}/{mo}.npz",**{k:np.asarray(x,np.float32) for k,x in A.items()})
            print(mo,len(A),"missing",miss[0],flush=True)
    print("done")


def score():
    import numpy as np,glob,json
    P=np.load("data/processed/pp_v5hist.npz"); PD=dict(zip(map(str,P["dates"]),P["cat"])); m=json.load(open("models/impact_overlay.json")); reg=np.array(m["cell_region"],object).reshape(m["grid"]).astype(str); E=~np.isin(reg,("Pacific","WEST other",""))
    F={}
    for f in sorted(glob.glob("data/processed/s189_refcst/*.npz")):
        z=np.load(f)
        for k in z.files: d,n=k.split("_"); F.setdefault(d,{})[n]=z[k]
    V=sorted(d for d,x in F.items() if 'soil' in x and 'apcp' in x); S=np.stack([F[d]["soil"] for d in V]); q80=np.nanpercentile(S,80,axis=0); print("days",len(V),"of",len(F),V[0],V[-1],"| cells without soil in East",int((E&np.isnan(q80)).sum()))
    rows=[]
    for d in V:
        x=F[d]
        if 'cape' not in x: continue
        pp=np.where(PD[d]>4,0,PD[d]); k=E&(x["apcp"]/25.4>=1.0)&(x["cape"]<150)&np.isfinite(x["soil"])&np.isfinite(q80)
        if k.any(): rows.append(np.column_stack([np.full(k.sum(),int(d)),pp[k],reg[k]=="NE",x["apcp"][k]/25.4,x["soil"][k]>=q80[k],x["cape"][k]]))
    A=np.concatenate(rows); pass
    def one(lab,q,boot=False):
        w=q[:,4]>0; y=q[:,1]>=3; a,b=y[~w].mean(),y[w].mean()
        print(f"{lab:28s} not wet {(~w).sum():5d} cells {len(np.unique(q[~w,0])):3d} days MDT+ {a:.1%} SLGT+ {(q[~w,1]>=2).mean():.0%} | wet {w.sum():5d} cells {len(np.unique(q[w,0])):3d} days MDT+ {b:.1%} SLGT+ {(q[w,1]>=2).mean():.0%} | ratio {a/b if b else np.nan:.2f}")
        if boot:
            D,ix=np.unique(q[:,0],return_inverse=True); T=np.stack([np.bincount(ix,g.astype(float),len(D)) for g in(~w,~w&y,w,w&y)],1)
            for sd in range(3):
                r=np.random.default_rng(sd); B=T[r.integers(0,len(D),(2000,len(D)))].sum(1); rr=(B[:,1]/B[:,0])/(B[:,3]/B[:,2]); print("    seed",sd,"ratio 2.5/50/97.5:",np.nanpercentile(rr,[2.5,50,97.5]).round(2))
    H=A[A[:,3]>=1.5]; one("PRIMARY rain >=1.5",H,True); one("  NE",H[H[:,2]>0]); one("  not NE",H[H[:,2]==0]); one("rain >=1.0",A,True)
    d=H[:,0].astype(int); sea=np.where(d//100%100>=10,d//10000,d//10000-1); y=H[:,1]>=3; w=H[:,4]>0; g=n=0
    for t in np.unique(sea):
        k=sea==t
        if not y[k].any(): print(t,"no MDT"); continue
        a=y[k&~w].mean() if (k&~w).any() else 0; b=y[k&w].mean() if (k&w).any() else 0; n+=1; g+=a<b; print(f"  season {t}: not wet {a:.0%} ({(k&~w).sum()}), wet {b:.0%} ({(k&w).sum()})")
    print("seasons with ratio <1:",g,"of",n)
    print("events (8+ MDT cells here): share of MDT cells the rule would lower")
    for t in np.unique(d[y]):
        k=(d==t)&y
        if k.sum()>=8: print(f"  {t} {k.sum():3d} cells NE {H[k,2].mean():.0%} lowered {np.mean(~w[k]):.0%}")


if __name__ == "__main__":
    pull() if sys.argv[1:] == ["pull"] else score()
