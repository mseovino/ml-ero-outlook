"""Out-of-fold verification of the ML outlook, head-to-head against WPC's issued ERO on identical days/points."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from sklearn.metrics import roc_auc_score

from . import config as C, grid
from .model import OOF_PATH

# WPC category -> probability: the midpoints of the official ranges ("none" is < 5%)
WPC_NOMINAL = np.array([0.02, 0.10, 0.27, 0.55, 0.80])
# ERO category probabilities were redefined on 2022-02-11 (previously MRGL 5-10, SLGT 10-20, MDT 20-50, HIGH >50%);
# verify only under the current definitions so WPC is judged against what it was forecasting.
ERO_DEFS_CHANGED = 20220211
CAT_NAMES = ["none", "MRGL", "SLGT", "MDT", "HIGH"]
SMOOTH_SIGMA = 1.0  # grid cells; applied to each forecast map like WPC's smooth contours


def to_category(p):
    return np.searchsorted(np.array(list(C.ERO_THRESHOLDS.values())), p, side="right")


def smooth_oof(df):
    """Gaussian-smooth each OOF probability map (land-masked, normalized so coastlines don't dilute)."""
    land = grid.land_mask().astype(float)
    norm = ndi.gaussian_filter(land, SMOOTH_SIGMA)
    out = np.empty(len(df), np.float32)
    for _, g in df.groupby(["init", "day"]).indices.items():
        m = np.zeros((grid.NY, grid.NX))
        iy, ix = df.iy.values[g], df.ix.values[g]
        m[iy, ix] = df.prob.values[g]
        out[g] = (ndi.gaussian_filter(m, SMOOTH_SIGMA) / np.maximum(norm, 1e-6))[iy, ix]
    return out


def _climatology(df, sigma=2.0):
    """Reference forecast: per-month event frequency at each gridpoint, Gaussian-smoothed in space
    (raw per-gridpoint frequencies of a rare event are too noisy to be a fair in-sample reference)."""
    land = grid.land_mask().astype(float)
    norm = ndi.gaussian_filter(land, sigma)
    mon = (df.valid // 100 % 100).to_numpy()
    out = np.empty(len(df))
    for m in np.unique(mon):
        s = mon == m
        hits = np.zeros((grid.NY, grid.NX))
        cnt = np.zeros((grid.NY, grid.NX))
        np.add.at(hits, (df.iy.values[s], df.ix.values[s]), df.label.values[s])
        np.add.at(cnt, (df.iy.values[s], df.ix.values[s]), 1)
        freq = ndi.gaussian_filter(np.where(cnt > 0, hits / np.maximum(cnt, 1), 0), sigma) / np.maximum(norm, 1e-6)
        out[s] = freq[df.iy.values[s], df.ix.values[s]]
    return out


region_of = grid.region_of


def _bootstrap_bs_diff(valid, err_a, err_b, n=1000, seed=0):
    """95% CI of Brier(a) - Brier(b) and P(a better), resampling whole forecast days."""
    g = pd.DataFrame({"v": valid, "a": err_a, "b": err_b}).groupby("v").agg(a=("a", "sum"), b=("b", "sum"),
                                                                            n=("a", "size"))
    idx = np.random.default_rng(seed).integers(0, len(g), (n, len(g)))
    a, b, cnt = (g[c].to_numpy()[idx].sum(1) for c in ("a", "b", "n"))
    diff = (a - b) / cnt
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return lo, hi, float((diff < 0).mean())


def brier(p, y):
    return float(np.mean((p - y) ** 2))


def _reliability(p, y, bins):
    b = np.clip(np.digitize(p, bins) - 1, 0, len(bins) - 2)
    cnt = np.bincount(b, minlength=len(bins) - 1)
    fp = np.bincount(b, p, minlength=len(bins) - 1) / np.maximum(cnt, 1)
    fo = np.bincount(b, y, minlength=len(bins) - 1) / np.maximum(cnt, 1)
    return fp[cnt > 0], fo[cnt > 0], cnt[cnt > 0]


def category_table(cat, y):
    rows = []
    for k in range(1, 5):
        sel = cat >= k
        rows.append(dict(level=f">={CAT_NAMES[k]}", area_pct=100 * sel.mean(),
                         obs_freq_in_area=y[sel].mean() if sel.any() else np.nan,
                         POD=y[sel].sum() / max(y.sum(), 1)))
    return pd.DataFrame(rows)


def _apply_ufvs_truth(df):
    """Replace labels with WPC's UFVS observations (days the UFVS archive covers only)."""
    from . import ufvs
    U = ufvs.load()
    df = df[df.valid.isin(list(U))].copy()
    lab = np.empty(len(df), np.int8)
    for v, idx in df.groupby("valid").indices.items():
        lab[idx] = U[v][df.iy.values[idx], df.ix.values[idx]]
    df["label"] = lab
    return df


def run(months=None, truth="labels", path=None, tag=""):
    df = pd.read_parquet(path or OOF_PATH)
    df["prob_s"] = smooth_oof(df)
    df = df[(df.wpc_cat >= 0) & (df.valid >= ERO_DEFS_CHANGED)]
    if truth == "ufvs":
        df = _apply_ufvs_truth(df)
    if months:
        df = df[(df.valid // 100 % 100).isin(months)]
    clim = _climatology(df)

    lines = ["# Verification: ML ERO vs WPC ERO (out-of-fold)\n",
             f"Rows: {len(df):,} land-point forecasts; inits {df.init.min()}–{df.init.max()}"
             + (f"; months {months}" if months else "") + "\n",
             "BSS is relative to a per-gridpoint monthly climatology. `WPC recal` maps each WPC category to its "
             "observed hit frequency in this same sample (the best possible calibration of WPC's categories).\n",
             "| Day | Event rate | BS ML | BS ML smoothed | BS WPC nominal | BS WPC recal | BSS ML (sm) | BSS WPC recal | AUC ML (sm) | AUC WPC |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    bins = np.array([0, .01, .02, .05, .1, .15, .2, .3, .4, .55, .7, 1.0001])
    cat_tables = []
    boot_rows = []
    for ax, day in zip(axes, C.LEAD_DAYS):
        s = (df.day == day).to_numpy()
        y = df.label.to_numpy()[s].astype(float)
        p, ps = df.prob.to_numpy()[s], df.prob_s.to_numpy()[s]
        wc = df.wpc_cat.to_numpy()[s]
        recal = pd.Series(y).groupby(wc).mean().reindex(range(5)).fillna(0).to_numpy()
        bs_c = brier(clim[s], y)
        bs = dict(ml=brier(p, y), ml_s=brier(ps, y), wn=brier(WPC_NOMINAL[wc], y), wr=brier(recal[wc], y))
        lines.append(f"| {day} | {y.mean():.4f} | {bs['ml']:.5f} | {bs['ml_s']:.5f} | {bs['wn']:.5f} | {bs['wr']:.5f} | "
                     f"{1 - bs['ml_s'] / bs_c:.3f} | {1 - bs['wr'] / bs_c:.3f} | "
                     f"{roc_auc_score(y, ps):.3f} | {roc_auc_score(y, wc):.3f} |")

        fp, fo, _ = _reliability(ps, y, bins)
        ax.plot(fp, fo, "o-", label="ML (smoothed)")
        wp = WPC_NOMINAL[1:]
        wo = recal[1:]
        ax.plot(wp, wo, "s--", label="WPC (category midpoints)")
        ax.plot([0, 1], [0, 1], "k:", lw=1)
        for thr in C.ERO_THRESHOLDS.values():
            ax.axvline(thr, color="0.85", lw=0.8, zorder=0)
        ax.set(title=f"Day {day} reliability", xlabel="forecast probability", xlim=(0, 0.9), ylim=(0, 0.9))
        ax.legend(loc="upper left")

        t_ml = category_table(to_category(ps), y).assign(source="ML", day=day)
        t_w = category_table(wc, y).assign(source="WPC", day=day)
        cat_tables += [t_ml, t_w]

        v = df.valid.to_numpy()[s]
        for ref, wp_ in (("WPC nominal", WPC_NOMINAL[wc]), ("WPC recal", recal[wc])):
            lo, hi, p_better = _bootstrap_bs_diff(v, (ps - y) ** 2, (wp_ - y) ** 2)
            boot_rows.append(dict(day=day, vs=ref, BS_diff=bs["ml_s"] - brier(wp_, y), CI95_lo=lo, CI95_hi=hi,
                                  P_ML_better=p_better))
    axes[0].set_ylabel("observed frequency")
    fig.tight_layout()
    fig.savefig(C.OUTPUT / (("reliability_ufvs" if truth == "ufvs" else "reliability") + tag + ".png"), dpi=120)

    lines += ["\n## Is the difference real? (bootstrap over forecast days)\n",
              "BS_diff = Brier(ML smoothed) − Brier(WPC); negative means ML is better. Days are resampled with "
              "replacement 1000×, so autocorrelation between points on the same day is respected.\n",
              pd.DataFrame(boot_rows).to_markdown(index=False, floatfmt=".5f")]

    # regional skill (approximate CSU-MLP regions); WPC recalibrated per day as above
    reg = region_of(grid.LATS[df.iy.values], grid.LONS[df.ix.values])
    rrows = []
    for day in C.LEAD_DAYS:
        s = (df.day == day).to_numpy()
        y_all = df.label.to_numpy().astype(float)
        wc_all = df.wpc_cat.to_numpy()
        recal = pd.Series(y_all[s]).groupby(wc_all[s]).mean().reindex(range(5)).fillna(0).to_numpy()
        for r in ["PCST", "SW", "ROCK", "NGP", "SGP", "MDWST", "SE", "NE"]:
            m = s & (reg == r)
            if m.sum() == 0 or y_all[m].sum() == 0:
                continue
            bs_c = brier(clim[m], y_all[m])
            rrows.append(dict(day=day, region=r, event_rate=y_all[m].mean(),
                              BSS_ML=1 - brier(df.prob_s.to_numpy()[m], y_all[m]) / bs_c,
                              BSS_WPC_recal=1 - brier(recal[wc_all[m]], y_all[m]) / bs_c))
    rt = pd.DataFrame(rrows)
    lines += ["\n## Skill by region (approx. CSU-MLP regions)\n", rt.to_markdown(index=False, floatfmt=".3f")]

    ct = pd.concat(cat_tables)[["day", "source", "level", "area_pct", "obs_freq_in_area", "POD"]]
    lines += ["\n## Category comparison\n",
              "Area = % of land points in the category or higher; obs freq should sit inside the category's range "
              "(MRGL 5–15%, SLGT 15–40%, MDT 40–70%, HIGH >70%).\n",
              ct.to_markdown(index=False, floatfmt=".3f")]
    report = "\n".join(lines)
    (C.OUTPUT / (("verification_ufvs" if truth == "ufvs" else "verification") + tag + ".md")).write_text(report, encoding="utf-8")
    print(report)
