#!/usr/bin/env python3
"""University persistence diagrams of internal major/skill structure (Course-Skill Atlas only).

Usage:
    python code/university_persistence.py

One point = one university + one major (mean of globally standardized 52-ability vectors over the latest
five years). For EVERY university with >= 30 unique major points, Vietoris-Rips persistent homology (ripser,
maxdim = 1) is computed under two point-cloud metrics:
    euclidean : Euclidean distance between standardized major vectors
    angular   : arccos(clipped cosine similarity) / pi
Diagrams are compared with Wasserstein-1, Wasserstein-2 (main) and bottleneck distance, all with the
L-infinity ground metric and diagonal projection; infinite H0 points are removed first.

Writes (inside university_persistence/): tables/, figures/, individual_diagrams/{euclidean,angular}/,
university_persistence_notes.md
"""

import sys
import warnings
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from persim import bottleneck
from ripser import ripser
from scipy import stats
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform
from sklearn.manifold import MDS
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", message=".*encountered in matmul")
warnings.filterwarnings("ignore", message="The input matrix is square")

ROOT = Path(__file__).resolve().parents[1]
from placeholder_filter import drop_placeholder
DATA_DIR = ROOT / "Course_Skill_Atlas_data"
OUT = ROOT / "results" / "university_persistence"
TABLES, FIGURES, INDIVIDUAL = OUT / "tables", OUT / "figures", OUT / "individual_diagrams"

MIN_SYLLABI = 10
MIN_UNIQUE_MAJORS = 30         # eligibility: distinct major vectors per university; no cap on the count of universities
MAXDIM = 1
POINT_METRICS = ["euclidean", "angular"]
DIAGRAM_METRICS = ["wasserstein2", "wasserstein1", "bottleneck"]     # first = main
N_SELECTED = 8                 # 4 most central + 4 most outlying universities in the diagram grids
N_LONGEST_MERGES = 3           # longest MST edges kept per university and metric
BLUE, ORANGE = "#2a78d6", "#eb6834"


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #

def read_table(stem: str) -> pd.DataFrame:
    for name, comp in ((f"{stem}.csv", None), (f"{stem}.gzip", "gzip")):
        p = DATA_DIR / name
        if p.exists():
            return pd.read_csv(p, compression=comp, low_memory=False)
    sys.exit(f"ERROR: {DATA_DIR / stem}.csv (or .gzip) not found.")


def load_university_clouds():
    meta = read_table("institution_fos_year")
    abilities = read_table("abilities_scores")
    if "id" not in meta.columns or "id" not in abilities.columns:
        sys.exit("ERROR: 'id' column missing from one of the input tables.")
    df = meta.merge(abilities, on="id", how="inner")
    df = drop_placeholder(df, abilities)
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    max_year = int(df["year"].max())
    year_lo, year_hi = max_year - 4, max_year
    df = df[(df["year"] >= year_lo) & (df["year"] <= year_hi)]
    if "syllabi_cnt" not in df.columns:
        sys.exit(f"ERROR: 'syllabi_cnt' column not found. Columns: {list(df.columns)}")
    df = df[pd.to_numeric(df["syllabi_cnt"], errors="coerce") >= MIN_SYLLABI]
    feature_cols = [c for c in abilities.columns if c != "id"]
    df = df.dropna(subset=feature_cols).reset_index(drop=True)
    print(f"Rows after filtering: {len(df)}  |  years {year_lo}-{year_hi}")
    if len(df) == 0:
        sys.exit("ERROR: no rows left after filtering.")
    df[feature_cols] = StandardScaler().fit_transform(df[feature_cols].to_numpy(dtype=float))
    points = df.groupby(["UnitID", "institution_name", "field_name"])[feature_cols].mean().reset_index()
    counts = points.groupby("UnitID").size()
    # Eligibility uses UNIQUE major vectors: identical vectors at the same university (present in the source
    # data for some institutions) collapse to a single point for persistence.
    unique_counts = points.groupby("UnitID")[feature_cols].apply(lambda g: len(np.unique(np.round(g.to_numpy(), 8), axis=0)))
    eligible = unique_counts[unique_counts >= MIN_UNIQUE_MAJORS]
    print(f"Universities with >= {MIN_UNIQUE_MAJORS} unique major points: {len(eligible)} of {len(counts)} "
          f"(with >= {MIN_UNIQUE_MAJORS} majors regardless of duplicates: {(counts >= MIN_UNIQUE_MAJORS).sum()}); all eligible are used")
    clouds = {}
    for uid in eligible.index:
        sub = points[points["UnitID"] == uid]
        clouds[int(uid)] = {"name": sub["institution_name"].iloc[0], "fields": sub["field_name"].tolist(),
                            "X": sub[feature_cols].to_numpy(dtype=float)}
    return clouds


# --------------------------------------------------------------------------- #
# Point-cloud metrics and persistence
# --------------------------------------------------------------------------- #

def point_distance_matrix(X: np.ndarray, metric: str) -> np.ndarray:
    if metric == "euclidean":
        return squareform(pdist(X))
    if metric == "angular":
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        cos = np.clip((X / norms) @ (X / norms).T, -1.0, 1.0)
        D = np.arccos(cos) / np.pi
        np.fill_diagonal(D, 0.0)
        return D
    raise ValueError(metric)


def finite(d: np.ndarray) -> np.ndarray:
    d = np.asarray(d).reshape(-1, 2)
    return d[np.isfinite(d[:, 1])]


def persistence_stats(dgms: list) -> dict:
    h0, h1 = finite(dgms[0]), finite(dgms[1])
    p0, p1 = h0[:, 1] - h0[:, 0], h1[:, 1] - h1[:, 0]
    return {"H0_finite_bar_count": len(h0), "H0_max_persistence": float(p0.max()) if len(p0) else 0.0,
            "H0_total_persistence": float(p0.sum()), "H1_bar_count": len(h1),
            "H1_max_persistence": float(p1.max()) if len(p1) else 0.0, "H1_total_persistence": float(p1.sum())}


# --------------------------------------------------------------------------- #
# Diagram distances (L-infinity ground metric, diagonal projection)
# --------------------------------------------------------------------------- #

def wasserstein_p(a: np.ndarray, b: np.ndarray, p: float) -> float:
    """Exact p-Wasserstein distance between finite diagrams via optimal assignment. Each point may be
    matched to a point of the other diagram (cost = L-inf distance) or to its diagonal projection
    (cost = persistence / 2). Empty diagrams are handled."""
    a, b = finite(a), finite(b)
    n, m = len(a), len(b)
    if n == 0 and m == 0:
        return 0.0
    da, db = (a[:, 1] - a[:, 0]) / 2, (b[:, 1] - b[:, 0]) / 2
    if n == 0:
        return float((db ** p).sum() ** (1 / p))
    if m == 0:
        return float((da ** p).sum() ** (1 / p))
    C = np.zeros((n + m, n + m))
    C[:n, :m] = np.abs(a[:, None, :] - b[None, :, :]).max(axis=2) ** p       # point-to-point
    C[:n, m:] = np.inf; C[np.arange(n), m + np.arange(n)] = da ** p          # a_i -> its diagonal projection
    C[n:, :m] = np.inf; C[n + np.arange(m), np.arange(m)] = db ** p          # b_j -> its diagonal projection
    C[n:, m:] = 0.0                                                           # diagonal-to-diagonal, free
    r, c = linear_sum_assignment(C)
    return float(C[r, c].sum() ** (1 / p))


def bottleneck_distance(a: np.ndarray, b: np.ndarray) -> float:
    a, b = finite(a), finite(b)
    if len(a) == 0 and len(b) == 0:
        return 0.0
    if len(a) == 0 or len(b) == 0:
        d = a if len(a) else b
        return float(((d[:, 1] - d[:, 0]) / 2).max())
    return float(bottleneck(a, b))


def diagram_distance(a, b, kind: str) -> float:
    if kind == "wasserstein2":
        return wasserstein_p(a, b, 2)
    if kind == "wasserstein1":
        return wasserstein_p(a, b, 1)
    if kind == "bottleneck":
        return bottleneck_distance(a, b)
    raise ValueError(kind)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #

def heatmap(D: pd.DataFrame, title: str, path: Path):
    order = leaves_list(linkage(squareform(D.to_numpy(), checks=False), method="average")) if D.to_numpy().max() > 0 else np.arange(len(D))
    names = [D.index[i] for i in order]
    M = D.to_numpy()[np.ix_(order, order)]
    fig, ax = plt.subplots(figsize=(14, 12), dpi=150)
    im = ax.imshow(M, cmap="Blues", interpolation="nearest")
    ax.set_xticks(range(len(names))); ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=90, fontsize=6); ax.set_yticklabels(names, fontsize=6)
    fig.colorbar(im, ax=ax, shrink=0.6, pad=0.01).set_label("Wasserstein-2 distance between diagrams")
    ax.set_title(f"{title} (rows/columns ordered by hierarchical clustering)", loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def kruskal_stress1(D: np.ndarray, coords: np.ndarray) -> float:
    dhat = squareform(np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2), checks=False)
    d = squareform(D, checks=False)
    return float(np.sqrt(((d - dhat) ** 2).sum() / (d ** 2).sum())) if (d ** 2).sum() > 0 else float("nan")


def mds_plot(D: pd.DataFrame, sizes: pd.Series, title: str, path: Path):
    coords = MDS(n_components=2, dissimilarity="precomputed", random_state=0, n_init=4,
                 normalized_stress="auto").fit_transform(D.to_numpy())
    stress1 = kruskal_stress1(D.to_numpy(), coords)
    fig, ax = plt.subplots(figsize=(10, 8.8), dpi=150)
    ax.scatter(coords[:, 0], coords[:, 1], s=6 * sizes.loc[D.index].to_numpy(), c=BLUE, alpha=0.7, edgecolors="white", linewidths=0.6)
    for (x, y), name in zip(coords, D.index):
        ax.annotate(name, (x, y), textcoords="offset points", xytext=(4, 3), fontsize=5.5, color="#52514e")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title(f"{title}\nMDS 2-D summary (marker size = major points); Kruskal stress-1 = {stress1:.3f}; axes are artificial",
                 loc="left", fontsize=10)
    ax.set_xlabel("MDS dimension 1"); ax.set_ylabel("MDS dimension 2")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return stress1


def metric_scatter(D_e: pd.DataFrame, D_a: pd.DataFrame, path: Path):
    x = squareform(D_e.to_numpy(), checks=False); y = squareform(D_a.to_numpy(), checks=False)
    rho = stats.spearmanr(x, y)
    fig, ax = plt.subplots(figsize=(7.5, 6.5), dpi=150)
    ax.scatter(x, y, s=10, c=BLUE, alpha=0.45, linewidths=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(color="#e1e0d9", linewidth=0.6); ax.set_axisbelow(True)
    ax.set_xlabel("H0 Wasserstein-2 distance, Euclidean point metric")
    ax.set_ylabel("H0 Wasserstein-2 distance, angular point metric")
    ax.set_title(f"Pairwise university persistence distances: Euclidean vs angular ({len(x)} pairs)", loc="left", fontsize=10)
    ax.text(0.02, 0.98, f"Spearman rho = {rho.statistic:.3f}\np = {rho.pvalue:.2g}", transform=ax.transAxes, va="top", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#c3c2b7"))
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return float(rho.statistic), float(rho.pvalue)


def diagram_grid(dgms: dict, chosen: list, roles: dict, sizes: pd.Series, metric: str, path: Path):
    ncol = 4; nrow = int(np.ceil(len(chosen) / ncol))
    lim = max((finite(dgms[u][d])[:, 1].max() if len(finite(dgms[u][d])) else 0) for u in chosen for d in (0, 1)) * 1.08
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 4.6 * nrow), dpi=150)
    for ax, uni in zip(axes.flat, chosen):
        h0, h1 = finite(dgms[uni][0]), finite(dgms[uni][1])
        ax.plot([0, lim], [0, lim], color="#898781", linewidth=0.8)
        ax.scatter(h0[:, 0], h0[:, 1], s=20, c=BLUE, alpha=0.8, label=f"H0 ({len(h0)} finite bars)")
        ax.scatter(h1[:, 0], h1[:, 1], s=22, c=ORANGE, marker="^", alpha=0.9, label=f"H1 ({len(h1)} bars)")
        ax.set_title(f"{uni}\n{roles[uni]}, {int(sizes[uni])} major points", fontsize=8.5, loc="left")
        ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_xlabel("birth", fontsize=8); ax.set_ylabel("death", fontsize=8)
        ax.tick_params(labelsize=7); ax.legend(fontsize=7, frameon=False, loc="lower right")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ax in axes.flat[len(chosen):]:
        ax.set_axis_off()
    fig.suptitle(f"Vietoris-Rips persistence diagrams, {metric} point metric (infinite H0 bar omitted; "
                 f"'central'/'outlier' by mean H0 Wasserstein-2 distance to other universities)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def individual_diagram(dgms: list, uid: int, name: str, n_points: int, n_unique: int, metric: str, path: Path):
    """One persistence diagram per university and point metric (H0 and H1 together)."""
    h0, h1 = finite(dgms[0]), finite(dgms[1])
    n_inf = int(np.isinf(np.asarray(dgms[0]).reshape(-1, 2)[:, 1]).sum())
    lim = max([h0[:, 1].max() if len(h0) else 0, h1[:, 1].max() if len(h1) else 0, 1e-9]) * 1.08
    fig, ax = plt.subplots(figsize=(5.5, 5.5), dpi=120)
    ax.plot([0, lim], [0, lim], color="#898781", linewidth=0.8)
    ax.scatter(h0[:, 0], h0[:, 1], s=22, c=BLUE, alpha=0.8, label=f"H0 ({len(h0)} finite bars; {n_inf} infinite bar omitted)")
    ax.scatter(h1[:, 0], h1[:, 1], s=24, c=ORANGE, marker="^", alpha=0.9, label=f"H1 ({len(h1)} bars)")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("birth"); ax.set_ylabel("death")
    ax.set_title(f"{name}\nUnitID {uid} | {n_points} major points ({n_unique} unique) | {metric} point metric", fontsize=9, loc="left")
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def safe_name(name: str) -> str:
    import re
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


# --------------------------------------------------------------------------- #
# Longest H0 merges via MST
# --------------------------------------------------------------------------- #

def longest_merges(D: np.ndarray, fields: list, k: int) -> list:
    mst = minimum_spanning_tree(D).tocoo()
    order = np.argsort(-mst.data)[:k]
    return [(fields[mst.row[i]], fields[mst.col[i]], float(mst.data[i])) for i in order]


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

NOTES = """# University persistence analysis: notes

- Records carrying the atlas placeholder ability profile are dropped first (see code/placeholder_filter.py).
  All outputs in this folder are recomputed from the raw Course-Skill Atlas files.
- Each university is a point cloud with one point per major (mean of globally standardized 52-ability vectors over
  the latest five years). ALL eligible universities are included: eligibility is at least {min_majors} UNIQUE major
  points (identical major vectors count once), with no cap on the number of universities.
- Euclidean point metric measures absolute standardized skill-vector difference between majors.
- Angular/cosine point metric (arccos of clipped cosine similarity, divided by pi) measures relative
  ability-profile shape, ignoring vector magnitude.
- Wasserstein-2 is the main diagram-comparison metric. Wasserstein-1 and bottleneck are supporting metrics.
  All three use the L-infinity ground metric with diagonal projection, and infinite H0 points are removed first.
- H0 tracks connected components: an H0 bar records the scale at which two groups of majors merge, and H0 is
  easier to interpret than H1.
- Long H0 bars mean some majors/groups stay separated until larger scale. The longest-merge table
  (tables/university_longest_H0_merges.csv) lists the MST edges behind the longest H0 separations.
- H1 should only be interpreted if features have meaningful persistence; many H1 bars here are short.
- A persistence-diagram point is a topological feature, not one major. An H0 point corresponds to a merge between
  two clusters of majors; the merge table names the two majors joined by that MST edge, not a single major.
- Identical major vectors at the same university collapse to zero-length H0 bars, which ripser omits; the summary
  table includes number_of_unique_major_points alongside number_of_major_points for this reason.
- Individual persistence diagrams for every eligible university are in individual_diagrams/<metric>/.
- MDS plots are 2-D summaries with artificial axes; the Kruskal stress-1 value in each title measures distortion.
  Read pairwise relations from the heatmaps and distance matrices.
"""


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True); FIGURES.mkdir(parents=True, exist_ok=True)
    for m in POINT_METRICS:
        (INDIVIDUAL / m).mkdir(parents=True, exist_ok=True)
    clouds = load_university_clouds()
    uids = list(clouds)
    names = {u: clouds[u]["name"] for u in uids}
    sizes = pd.Series({names[u]: len(clouds[u]["X"]) for u in uids})
    print(f"Universities analysed: {len(uids)}")

    dgms = {m: {} for m in POINT_METRICS}
    summary, merges = [], []
    for u in uids:
        X, fields = clouds[u]["X"], clouds[u]["fields"]
        n_unique = int(len(np.unique(np.round(X, 8), axis=0)))
        for m in POINT_METRICS:
            D = point_distance_matrix(X, m)
            d = ripser(D, distance_matrix=True, maxdim=MAXDIM)["dgms"]
            dgms[m][names[u]] = d
            individual_diagram(d, u, names[u], len(X), n_unique, m, INDIVIDUAL / m / f"{safe_name(names[u])}_{u}_{m}.png")
            summary.append({"UnitID": u, "institution_name": names[u], "number_of_major_points": len(X),
                            "number_of_unique_major_points": n_unique, "point_metric": m, **persistence_stats(d)})
            for rank, (f1, f2, dist) in enumerate(longest_merges(D, fields, N_LONGEST_MERGES), start=1):
                merges.append({"UnitID": u, "institution_name": names[u], "point_metric": m, "merge_rank": rank,
                               "field_1": f1, "field_2": f2, "merge_distance": dist})
    summary = pd.DataFrame(summary).sort_values(["point_metric", "number_of_major_points"], ascending=[True, False])
    summary.to_csv(TABLES / "university_persistence_summary.csv", index=False)
    pd.DataFrame(merges).to_csv(TABLES / "university_longest_H0_merges.csv", index=False)
    dup = summary[summary["point_metric"] == "euclidean"]
    print(f"Universities with duplicated major vectors: {(dup['number_of_unique_major_points'] < dup['number_of_major_points']).sum()} of {len(dup)}")
    for m in POINT_METRICS:
        s = summary[summary["point_metric"] == m]
        print(f"  {m}: H1 bars per university median {s['H1_bar_count'].median():g}, max {s['H1_bar_count'].max()}; "
              f"H1 max persistence median {s['H1_max_persistence'].median():.3f} vs H0 max persistence median {s['H0_max_persistence'].median():.3f}")
    print("Saved: tables/university_persistence_summary.csv, tables/university_longest_H0_merges.csv")
    print(f"Saved: {len(uids)} individual diagrams per metric in individual_diagrams/euclidean/ and individual_diagrams/angular/")

    # Pairwise diagram distances: 2 point metrics x 2 dims x 3 diagram metrics.
    uni_names = [names[u] for u in uids]
    long_rows, matrices = [], {}
    for m in POINT_METRICS:
        for dim in (0, 1):
            for dm in DIAGRAM_METRICS:
                M = np.zeros((len(uids), len(uids)))
                for i, j in combinations(range(len(uids)), 2):
                    dist = diagram_distance(dgms[m][uni_names[i]][dim], dgms[m][uni_names[j]][dim], dm)
                    M[i, j] = M[j, i] = dist
                    long_rows.append({"university_A": uni_names[i], "university_B": uni_names[j], "UnitID_A": uids[i], "UnitID_B": uids[j],
                                      "point_metric": m, "homology_dim": f"H{dim}", "diagram_metric": dm, "distance": dist})
                df = pd.DataFrame(M, index=uni_names, columns=uni_names); df.index.name = "institution_name"
                matrices[(m, dim, dm)] = df
                df.to_csv(TABLES / f"university_persistence_distance_matrix_{m}_H{dim}_{dm}.csv")
        print(f"  diagram distances computed for {m}")
    pd.DataFrame(long_rows).to_csv(TABLES / "university_persistence_distances_long.csv", index=False)
    print(f"Saved: tables/university_persistence_distances_long.csv ({len(long_rows)} rows) and {len(matrices)} distance matrices")

    # Main figures: H0 Wasserstein-2 heatmaps and MDS for each point metric.
    for m in POINT_METRICS:
        D = matrices[(m, 0, "wasserstein2")]
        heatmap(D, f"University H0 persistence diagrams, {m} point metric, Wasserstein-2",
                FIGURES / f"university_persistence_{m}_H0_wasserstein2_heatmap.png")
        s1 = mds_plot(D, sizes, f"University H0 persistence diagrams, {m} point metric, Wasserstein-2",
                      FIGURES / f"university_persistence_{m}_H0_wasserstein2_mds.png")
        print(f"  {m}: H0 W2 heatmap and MDS saved (MDS Kruskal stress-1 = {s1:.3f})")

    rho, p = metric_scatter(matrices[("euclidean", 0, "wasserstein2")], matrices[("angular", 0, "wasserstein2")],
                            FIGURES / "euclidean_vs_angular_persistence_distance_scatter.png")
    print(f"Euclidean vs angular H0 W2 pairwise distances: Spearman rho = {rho:.3f}, p = {p:.2g}; scatter saved")

    # Selected diagrams: 4 most central + 4 most outlying universities by mean H0 W2 distance, per metric.
    for m in POINT_METRICS:
        D = matrices[(m, 0, "wasserstein2")]
        mean_d = D.sum(axis=1) / (len(D) - 1)
        central = mean_d.nsmallest(N_SELECTED // 2).index.tolist(); outliers = mean_d.nlargest(N_SELECTED // 2).index.tolist()
        roles = {**{u: "central" for u in central}, **{u: "outlier" for u in outliers}}
        diagram_grid(dgms[m], central + outliers, roles, sizes, m, FIGURES / f"selected_university_persistence_diagrams_{m}.png")
    print("Saved: selected_university_persistence_diagrams_euclidean.png and _angular.png")

    (OUT / "university_persistence_notes.md").write_text(NOTES.format(min_majors=MIN_UNIQUE_MAJORS))
    print("Saved: university_persistence_notes.md")


if __name__ == "__main__":
    main()
