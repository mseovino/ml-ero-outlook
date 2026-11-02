import pandas as pd, datetime as dt
g = pd.read_csv("data/raw/stage4_01h/grib_meta.csv", dtype=str)
print("messages", len(g), "files", g.valid_end_utc.nunique(), "multi-message files", int((g.groupby("valid_end_utc").size() > 1).sum()))
for c in ["stepType","startStep","endStep","stepUnits","lengthOfTimeRange","indicatorOfUnitForTimeRange","shortName","name","units","gridType","Nx","Ny","bitmapPresent","missingValue","numberOfValues","packingType","centre","subCentre","generatingProcessIdentifier","discipline","parameterCategory","parameterNumber","typeOfStatisticalProcessing"]:
    vc = g[c].value_counts(dropna=False)
    print(f"{c}: " + "; ".join(f"{k}={v}" for k, v in vc.head(6).items()) + (" ..." if len(vc) > 6 else ""))
# valid time from metadata = dataDate/dataTime + endStep (hours) vs filename
ref = pd.to_datetime(g.dataDate + g.dataTime.str.zfill(4), format="%Y%m%d%H%M")
end = ref + pd.to_timedelta(g.endStep.astype(int), unit="h")
start = ref + pd.to_timedelta(g.startStep.astype(int), unit="h")
fn = pd.to_datetime(g.valid_end_utc, format="%Y-%m-%dT%HZ")
print("metadata end == filename hour:", int((end == fn).sum()), "of", len(g), "; interval hours:", (end - start).dt.total_seconds().div(3600).value_counts().to_dict())
bad = g[end != fn]; print(bad[["valid_end_utc","dataDate","dataTime","startStep","endStep"]].head(10).to_string())
for c in ["numberOfMissing","n_eq_missingValue","n_negative"]:
    x = pd.to_numeric(g[c], errors="coerce"); print(c, "min", x.min(), "median", x.median(), "max", x.max())
mx = pd.to_numeric(g.max_valid, errors="coerce"); mn = pd.to_numeric(g.min_valid, errors="coerce")
print("min_valid range", mn.min(), mn.max(), "; max_valid range", mx.min(), mx.max())
print("max_valid > 150 mm/h:", g[mx > 150][["valid_end_utc","max_valid"]].to_string()[:1500])
nm = pd.to_numeric(g.n_eq_missingValue); print("files with missing count > median+50k:", int((nm > nm.median() + 50000).sum()))
print(g.loc[nm.nlargest(8).index, ["valid_end_utc","n_eq_missingValue","max_valid"]].to_string())
