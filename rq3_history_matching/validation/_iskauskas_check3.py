"""Iskauskas protocol, check 3: the small-region / disconnected-region warning (Iskauskas et al.
2024, JSS 109(10) §6), which cautions that generate_new_design underperforms when the NROY
region is orders of magnitude smaller than its superset or is disconnected. both are quantified
read-only from artefacts on disk.

(a) NROY fraction of its superset (n_nroy / 50,000-point wave-1 grid), in orders of magnitude.
(b) geometry of the survivors, normalised to the prior box: nearest-neighbour distance
    distribution, and single-linkage connectedness via the Euclidean minimum spanning tree of a
    k-NN graph (n_components at a threshold = MST edges above it, + 1); a large gap between the
    bulk and largest MST edges flags a disconnected NROY, a smooth distribution one blob.

the k-NN-graph MST is the standard scalable surrogate for the Euclidean MST underlying
single-linkage clustering; k is raised until the graph is connected so the merge structure is
exact. writes results/version_switch/nroy_geometry.csv (one row per sim).
"""
import os

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
from scipy.spatial import cKDTree

HM = "results/hmer_weekly"
OUT_DIR = "results/version_switch"
N_GRID = 50000            # wave-1 strict-max sweep superset (hmw_5, truth_check n_grid)
NROY_FRAC = {74: 0.02268, 58: 0.36218, 2: 0.73518}   # from nroy_truth_check_sim{S}_gated.csv
N_NROY = {74: 1134, 58: 18109, 2: 36759}


def load_normalised(sim, ranges):
    df = pd.read_csv(f"{HM}/nroy_wave1_sim{sim}_gated.csv")
    assert list(df.columns) == list(ranges["param"]), \
        f"sim{sim} column/range order mismatch"
    X = df.to_numpy(np.float64)
    lo = ranges["lo"].to_numpy(np.float64)
    hi = ranges["hi"].to_numpy(np.float64)
    Xn = (X - lo) / (hi - lo)             # prior box -> [0,1]^31
    return Xn


def knn_mst(Xn, k0=15):
    """symmetric k-NN graph, k raised until connected; return its MST edge lengths."""
    n = Xn.shape[0]
    tree = cKDTree(Xn)
    k = min(k0, n - 1)
    while True:
        dist, idx = tree.query(Xn, k=k + 1)      # +1: self at col 0
        rows = np.repeat(np.arange(n), k)
        cols = idx[:, 1:].reshape(-1)
        vals = dist[:, 1:].reshape(-1)
        g = csr_matrix((vals, (rows, cols)), shape=(n, n))
        g = g.maximum(g.T)                        # symmetrise (single-linkage is undirected)
        ncomp, _ = connected_components(g, directed=False)
        if ncomp == 1 or k >= min(n - 1, 200):
            break
        k = min(k * 2, n - 1)
    mst = minimum_spanning_tree(g)
    edges = mst.data[mst.data > 0]
    return edges, k, ncomp, dist[:, 1], mst       # dist[:,1] = NN distance per point


def single_linkage_at(mst, n, t):
    """cut the (symmetric) MST at threshold t: keep edges <= t, count clusters & sizes.
    n_clusters = connected components of the sub-MST; largest_frac = biggest cluster / n."""
    m = mst.copy()
    m.data[m.data > t] = 0.0
    m.eliminate_zeros()
    ncomp, labels = connected_components(m, directed=False)
    sizes = np.bincount(labels)
    return ncomp, int(sizes.max()), sizes.max() / n, int(np.sum(sizes == 1))


def main():
    ranges = pd.read_csv(f"{OUT_DIR}/prior_box_ranges.csv")
    rows = []
    for sim in (74, 58, 2):
        Xn = load_normalised(sim, ranges)
        n = Xn.shape[0]
        assert n == N_NROY[sim], f"sim{sim}: {n} rows != expected {N_NROY[sim]}"
        edges, k_used, ncomp_knn, nn, mst = knn_mst(Xn)

        frac = NROY_FRAC[sim]
        oom = np.log10(1.0 / frac)                # orders of magnitude smaller than superset
        nn_pct = np.percentile(nn, [0, 50, 90, 99, 100])
        # gap ratio = largest MST edge / median MST edge; big => a disconnected split.
        med_edge = float(np.median(edges))
        max_edge = float(edges.max())
        gap_ratio = max_edge / med_edge
        # NN-distance bimodality proxy: dip between the two halves of the histogram.
        hist, bin_edges = np.histogram(nn, bins=40)
        nn_mean = float(nn.mean())

        # single-linkage cluster-size distribution at a few thresholds (fractions of
        # the NN-distance median, spanning below to well above the largest MST edge)
        med_nn = float(np.median(nn))
        thr = {"0.5x_medNN": 0.5 * med_nn, "1.0x_medNN": med_nn,
               "2.0x_medNN": 2.0 * med_nn, "5.0x_medNN": 5.0 * med_nn}
        sl = {}
        for name, t in thr.items():
            nc, big, bigfrac, single = single_linkage_at(mst, n, t)
            sl[name] = (t, nc, big, bigfrac, single)

        row = dict(
            sim=sim, n_nroy=n, n_grid=N_GRID, nroy_frac=frac,
            orders_of_magnitude_smaller=round(oom, 3),
            knn_k_used=k_used, knn_graph_components=ncomp_knn,
            nn_dist_min=nn_pct[0], nn_dist_mean=nn_mean, nn_dist_median=nn_pct[1],
            nn_dist_p90=nn_pct[2], nn_dist_p99=nn_pct[3], nn_dist_max=nn_pct[4],
            mst_edge_median=med_edge, mst_edge_max=max_edge,
            mst_gap_ratio=round(gap_ratio, 2))
        for name, (t, nc, big, bigfrac, single) in sl.items():
            row[f"sl_{name}_nclusters"] = nc
            row[f"sl_{name}_largest_frac"] = round(bigfrac, 5)
            row[f"sl_{name}_nsingletons"] = single
        rows.append(row)

        print(f"\nsim{sim}: n={n} ({100*frac:.2f}% of {N_GRID}, {oom:.2f} orders of magnitude smaller)")
        print(f"  kNN graph: k={k_used}, connected components={ncomp_knn}")
        print(f"  NN dist [min,med,p90,p99,max] = "
              f"[{nn_pct[0]:.4f}, {nn_pct[1]:.4f}, {nn_pct[2]:.4f}, {nn_pct[3]:.4f}, {nn_pct[4]:.4f}]  mean {nn_mean:.4f}")
        print(f"  MST edges: median={med_edge:.4f} max={max_edge:.4f}  max/median gap ratio={gap_ratio:.2f}")
        print(f"  single-linkage cluster-size distribution:")
        for name, (t, nc, big, bigfrac, single) in sl.items():
            print(f"    cut@{name}={t:.4f}: {nc} clusters, largest={big} ({100*bigfrac:.2f}%), singletons={single}")

    out = f"{OUT_DIR}/nroy_geometry.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
