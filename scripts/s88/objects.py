"""Section 88 step 2a A2 / A3: exceedance objects and event clusters from the exceedance windows (exc{d} in
data/processed/s88/expo/expo_<D>.npz). Severity-blind: reads no impact data.

Nodes = valid windows with R_d >= 1 (pixel, window end). Consecutive window ends at one pixel are collapsed into runs
(split at the 12Z ERO-day boundary); two runs are linked if their pixel centres are <= LINK_KM apart (great-circle)
and their time intervals are <= GAP_H apart - equivalent to "some pair of their nodes is within LINK_KM and GAP_H".
Event cluster = connected component over the whole period; daily object = connected component of the edges inside
one ERO day; objects need >= MIN_PIX distinct pixels.
    python -m scripts.s88.objects [LINK_KM]      -> data/processed/s88/objects_<km>km_d{1,3,6}.npz, objects report
"""
import datetime as dt
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ero import config as C

EXPO = C.PROCESSED / "s88" / "expo"
GEO = C.PROCESSED / "s88" / "hrap_ffg_nn.npz"
FIRST = dt.date(2024, 10, 11)
GAP_H, MIN_PIX, R_EARTH = 3, 3, 6371.0
DURS = (1, 3, 6)


def load_nodes(d):
    """All exceedance windows: arrays iy, ix, t (hours since 12Z FIRST, window end), R, Q, FFG, spike, day index."""
    cols = []
    for f in sorted(EXPO.glob("expo_*.npz")):
        day = dt.datetime.strptime(f.stem[5:], "%Y%m%d").date()
        x = np.load(f)[f"exc{d}"]
        if len(x):
            di = (day - FIRST).days
            cols.append(np.column_stack([x[:, 0], x[:, 1], di * 24 + x[:, 2], x[:, 3], x[:, 4], x[:, 5], x[:, 7],
                                         np.full(len(x), di)]))
    a = np.concatenate(cols)
    return {k: a[:, i] for i, k in enumerate(["iy", "ix", "t", "R", "Q", "FFG", "spike", "day"])}


def runs(n):
    """Collapse consecutive window ends per pixel and day into runs [t0, t1]."""
    pix = n["iy"].astype(np.int64) * 2000 + n["ix"].astype(np.int64)
    o = np.lexsort((n["t"], pix))
    p, t, day = pix[o], n["t"][o], n["day"][o]
    new = np.ones(len(p), bool)
    new[1:] = (p[1:] != p[:-1]) | (t[1:] != t[:-1] + 1) | (day[1:] != day[:-1])
    rid = np.cumsum(new) - 1
    first = np.flatnonzero(new)
    last = np.r_[first[1:] - 1, len(p) - 1]
    node_run = np.empty(len(p), np.int64)
    node_run[o] = rid
    return {"pix": p[first], "t0": t[first], "t1": t[last], "day": day[first],
            "rmax": np.maximum.reduceat(n["R"][o], first)}, node_run


def link(r, xyz, link_km, block_h=48):
    """Edges between runs within link_km and GAP_H hours; time-blocked KD-tree pair search."""
    chord = 2 * np.sin(link_km / (2 * R_EARTH))
    edges = []
    tmin, tmax = r["t0"].min(), r["t1"].max()
    for T in np.arange(tmin, tmax + 1, block_h):
        # runs that start in this block, against all runs overlapping [T - GAP_H, T + block_h + GAP_H]
        a = np.flatnonzero((r["t0"] >= T) & (r["t0"] < T + block_h))
        b = np.flatnonzero((r["t1"] >= T - GAP_H) & (r["t0"] < T + block_h + GAP_H))
        if not len(a):
            continue
        ta, tb = cKDTree(xyz[a]), cKDTree(xyz[b])
        for i, js in enumerate(ta.query_ball_tree(tb, chord)):
            if not js:
                continue
            ia, jb = a[i], b[np.asarray(js)]
            gap = np.maximum(r["t0"][ia], r["t0"][jb]) - np.minimum(r["t1"][ia], r["t1"][jb])
            jb = jb[(gap <= GAP_H) & (jb != ia)]
            if len(jb):
                edges.append(np.column_stack([np.full(len(jb), ia), jb]))
    return np.unique(np.sort(np.concatenate(edges), 1), axis=0) if edges else np.zeros((0, 2), np.int64)


def components(n_nodes, e):
    g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n_nodes, n_nodes))
    return connected_components(g, directed=False)[1]


def build(d, link_km):
    g = np.load(GEO)
    n = load_nodes(d)
    r, node_run = runs(n)
    iy, ix = r["pix"] // 2000, r["pix"] % 2000
    lat, lon = np.radians(g["lat"][iy, ix].astype(float)), np.radians(g["lon"][iy, ix].astype(float))
    xyz = np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    e = link(r, xyz, link_km)
    cluster = components(len(r["t0"]), e)
    same_day = r["day"][e[:, 0]] == r["day"][e[:, 1]]
    obj = components(len(r["t0"]), e[same_day])
    # objects with >= MIN_PIX distinct pixels
    _, first = np.unique(np.column_stack([obj, r["pix"]]), axis=0, return_index=True)
    npix = np.bincount(obj[first], minlength=obj.max() + 1)
    keep = npix[obj] >= MIN_PIX
    # verification of the threshold on every edge
    dist = 2 * R_EARTH * np.arcsin(np.clip(np.linalg.norm(xyz[e[:, 0]] - xyz[e[:, 1]], axis=1) / 2, 0, 1))
    gap = np.maximum(r["t0"][e[:, 0]], r["t0"][e[:, 1]]) - np.minimum(r["t1"][e[:, 0]], r["t1"][e[:, 1]])
    out = C.PROCESSED / "s88" / f"objects_{link_km:g}km_d{d}.npz"
    np.savez_compressed(out, run_pix=r["pix"], run_t0=r["t0"], run_t1=r["t1"], run_day=r["day"], run_rmax=r["rmax"],
                        run_obj=obj, run_cluster=cluster, run_keep=keep, obj_npix=npix, node_run=node_run,
                        edge_max_km=dist.max() if len(e) else 0, edge_max_gap=gap.max() if len(e) else 0)
    return r, obj, cluster, keep, npix, e, dist, gap, xyz


def report(d, link_km, r, obj, cluster, keep, npix, e, dist, gap):
    lines = [f"d = {d} h, link {link_km:g} km / {GAP_H} h: {len(r['t0'])} runs, {len(e)} edges; "
             f"max edge distance {dist.max():.2f} km, max edge time gap {gap.max():.0f} h "
             f"({'OK' if dist.max() <= link_km + 1e-6 and gap.max() <= GAP_H else 'THRESHOLD VIOLATED'})"]
    ko = np.unique(obj[keep])
    a = npix[ko]
    lines.append(f"  daily objects (>= {MIN_PIX} px): {len(ko)}; pixels per object median {np.median(a):.0f}, "
                 f"p90 {np.percentile(a, 90):.0f}, p99 {np.percentile(a, 99):.0f}, max {a.max()}")
    cl, ob, px, t0, t1 = cluster[keep], obj[keep], r["pix"][keep], r["t0"][keep], r["t1"][keep]
    uc, inv = np.unique(cl, return_inverse=True)
    objs_per = np.bincount(np.unique(np.column_stack([inv, ob]), axis=0)[:, 0], minlength=len(uc))
    pix_per = np.bincount(np.unique(np.column_stack([inv, px]), axis=0)[:, 0], minlength=len(uc))
    tmin = np.full(len(uc), np.inf); np.minimum.at(tmin, inv, t0)
    tmax = np.full(len(uc), -np.inf); np.maximum.at(tmax, inv, t1)
    dur = tmax - tmin + 1
    big = pix_per.argmax()
    start = dt.datetime.combine(FIRST, dt.time(12)) + dt.timedelta(hours=float(tmin[big] - 1))
    lines.append(f"  event clusters: {len(uc)}; objects per cluster median {np.median(objs_per):.0f}, max "
                 f"{objs_per.max()}; duration (h) median {np.median(dur):.0f}, p99 {np.percentile(dur, 99):.0f}, max "
                 f"{dur.max():.0f}")
    lines.append(f"  largest cluster (by unique pixels): {pix_per[big]} px = {pix_per[big] / pix_per.sum():.1%} of "
                 f"cluster pixel-area, {objs_per[big]} objects = {objs_per[big] / len(ko):.1%} of objects, duration "
                 f"{dur[big]:.0f} h, window ends from {start:%Y-%m-%d %HZ}")
    return lines


def brute_check(r, obj, xyz, link_km, days=(150, 300, 450)):
    """On sampled days: no pair of runs in different objects within link_km and GAP_H (brute force)."""
    bad = 0
    for di in days:
        i = np.flatnonzero(r["day"] == di)
        if len(i) < 2 or len(i) > 20000:
            continue
        dd = 2 * R_EARTH * np.arcsin(np.clip(np.linalg.norm(xyz[i][:, None] - xyz[i][None], axis=2) / 2, 0, 1))
        gp = np.maximum(r["t0"][i][:, None], r["t0"][i][None]) - np.minimum(r["t1"][i][:, None], r["t1"][i][None])
        close = (dd <= link_km) & (gp <= GAP_H)
        bad += int((close & (obj[i][:, None] != obj[i][None])).sum())
    return bad


if __name__ == "__main__":
    km = float(sys.argv[1]) if len(sys.argv) > 1 else 40.0
    out = []
    for d in DURS:
        r, obj, cluster, keep, npix, e, dist, gap, xyz = build(d, km)
        out += report(d, km, r, obj, cluster, keep, npix, e, dist, gap)
        out.append(f"  brute-force check on sampled days: {brute_check(r, obj, xyz, km)} close pairs in different objects")
        print("\n".join(out[-5:]), flush=True)
    rep = C.OUTPUT / f"s88_objects_{km:g}km.txt"
    rep.write_text("\n".join(out) + "\n", encoding="utf-8")
