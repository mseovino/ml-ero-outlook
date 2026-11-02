import eccodes, glob, collections, numpy as np
fs = sorted(glob.glob("data/raw/ffg/5kmffg_*.grb2"))
keys = ["dataDate","dataTime","stepType","startStep","endStep","lengthOfTimeRange","units","Nx","Ny","bitmapPresent","missingValue","numberOfValues","typeOfStatisticalProcessing"]
C = collections.Counter(); per = collections.defaultdict(list); bad = []
for f in fs:
    with open(f, "rb") as fh:
        durs = []
        while (m := eccodes.codes_grib_new_from_file(fh)) is not None:
            g = {k: (eccodes.codes_get(m, k) if eccodes.codes_is_defined(m, k) else None) for k in keys}
            v = eccodes.codes_get_values(m); mv = g["missingValue"]; ok = v[v != mv]
            d = g["lengthOfTimeRange"]; durs.append(d)
            if str(g["dataDate"]) != f[-15:-7] or g["dataTime"] != 0: bad.append((f[-15:], "date", g["dataDate"], g["dataTime"]))
            C[(d, g["stepType"], g["startStep"], g["endStep"], g["units"], g["Nx"], g["Ny"], g["bitmapPresent"], g["missingValue"])] += 1
            per[d].append((int((v == mv).sum()), float(ok.min()) if ok.size else np.nan, float(ok.max()) if ok.size else np.nan, int((ok <= 0).sum())))
            if not ok.size: bad.append((f[-15:], "all missing", d))
            eccodes.codes_release(m)
        if durs != [1, 3, 6, 12, 24]: bad.append((f[-15:], "durations", durs))
print(len(fs), "files"); [print(k, n) for k, n in C.items()]
import collections as cc; print("problems by kind:", cc.Counter((b[1], b[2] if b[1]=="all missing" else "") for b in bad)); print([b for b in bad if not (b[1]=="all missing" and b[2] in (12,24))][:10]); m1=min(x[1] for x in per[1]); print("1h min valid", m1)
for d, a in sorted(per.items()):
    a = np.array(a); print(f"{d:2d} h: missing px min/median/max {a[:,0].min():.0f}/{np.median(a[:,0]):.0f}/{a[:,0].max():.0f}; value min {np.nanmin(a[:,1]):.2f} max {np.nanmax(a[:,2]):.1f} mm; files with values <= 0: {(a[:,3] > 0).sum()} (max count {a[:,3].max():.0f})")
