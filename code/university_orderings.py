#!/usr/bin/env python3
"""Alternative row orderings for the university H0 Wasserstein-2 heatmaps (no-placeholder data).

Usage:
    python code/university_orderings.py

Reads the saved distance matrices and writes, for each point metric (euclidean, angular):
    results/university_persistence/figures/orderings/heatmap_<metric>_by_clustering.png        (same order as the main figure, with a sector strip)
    results/university_persistence/figures/orderings/heatmap_<metric>_by_vocational_share.png  (sorted by share of applied majors, low -> high)
    results/university_persistence/figures/orderings/heatmap_<metric>_by_sector.png            (grouped by sector, clustered within sector)
    results/university_persistence/figures/orderings/heatmap_<metric>_by_size.png              (30 institutions with IPEDS graduate counts, small -> large)
The same order is used on both axes. A CSV of the ordering features is written to tables/.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

ROOT = Path(__file__).resolve().parents[1]
from placeholder_filter import drop_placeholder

DATA = ROOT / "Course_Skill_Atlas_data"
OUT = ROOT / "results" / "university_persistence"
TABLES, FIG = OUT / "tables", OUT / "figures" / "orderings"
VOCATIONAL = {"Nursing", "Mechanic / Repair Tech", "Cosmetology", "Culinary Arts", "Public Safety", "Health Technician",
              "Dentistry", "Criminal Justice", "Transportation", "Agriculture", "Fitness and Leisure", "Basic Skills",
              "Basic Computer Skills", "Accounting", "Marketing", "Nutrition", "Social Work", "Architecture", "Engineering",
              "Medicine", "Business", "Education", "Law"}
SECTOR_SHORT = {"Public, 2-year": "Public 2-yr", "Public, 4-year or above": "Public 4-yr",
                "Private not-for-profit, 4-year or above": "Private 4-yr"}
SECTOR_ORDER = ["Public 2-yr", "Public 4-yr", "Private 4-yr", "unknown"]
SECTOR_COLOURS = {"Public 2-yr": "#2a78d6", "Public 4-yr": "#eb6834", "Private 4-yr": "#1baf7a", "unknown": "#c3c2b7"}


def load_features(names: pd.Index) -> pd.DataFrame:
    S = pd.read_csv(TABLES / "university_persistence_summary.csv")
    uid = S.drop_duplicates("institution_name").set_index("institution_name").UnitID.reindex(names)
    meta = pd.read_csv(DATA / "institution_fos_year.gzip", compression="gzip", low_memory=False)
    ab = pd.read_csv(DATA / "abilities_scores.gzip", compression="gzip", low_memory=False)
    df = drop_placeholder(meta.merge(ab, on="id"), ab)
    df = df[(df.year >= 2013) & (df.year <= 2017) & (df.syllabi_cnt >= 10)]
    sub = df[df.UnitID.isin(uid.values)]
    majors = sub.groupby("UnitID").field_name.agg(set)
    inst = meta.drop_duplicates("UnitID").set_index("UnitID")
    F = pd.DataFrame(index=names)
    F["UnitID"] = uid.values
    F["sector"] = [SECTOR_SHORT.get(inst.sector.get(u), "unknown") if isinstance(inst.sector.get(u), str) else "unknown" for u in uid.values]
    F["vocational_share"] = [len(majors[u] & VOCATIONAL) / len(majors[u]) for u in uid.values]
    F["n_majors"] = [len(majors[u]) for u in uid.values]
    ip = pd.read_csv(DATA / "ipeds_2digit_grads_2000_2017.csv")
    grads = ip[(ip.year >= 2013) & (ip.year <= 2017)].groupby(["UnitID", "year"]).graduates_cnt.sum().groupby("UnitID").mean()
    F["graduates_per_year"] = grads.reindex(uid.values).values
    return F


def draw(D: pd.DataFrame, order: list, title: str, path: Path, sectors: pd.Series, strip_values: pd.Series = None, strip_label: str = ""):
    names = list(order)
    M = D.loc[names, names].to_numpy()
    fig = plt.figure(figsize=(14.5, 12), dpi=150)
    gs = fig.add_gridspec(1, 3, width_ratios=[0.35, 30, 1], wspace=0.02)
    ax_s, ax, ax_c = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
    im = ax.imshow(M, cmap="Blues", interpolation="nearest", aspect="auto")
    ax.set_xticks(range(len(names))); ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=90, fontsize=6); ax.set_yticklabels([])
    # left strip: sector colour, plus optional numeric annotation
    cols = [SECTOR_COLOURS[sectors[n]] for n in names]
    ax_s.imshow(np.arange(len(names))[:, None], cmap=matplotlib.colors.ListedColormap(cols), aspect="auto", interpolation="nearest")
    ax_s.set_xticks([]); ax_s.set_yticks(range(len(names)))
    if strip_values is not None:
        ax_s.set_yticklabels([f"{n}  [{strip_values[n]:.2f}]" for n in names], fontsize=6)
        ax_s.set_xlabel(strip_label, fontsize=7)
    else:
        ax_s.set_yticklabels(names, fontsize=6)
    ax_s.tick_params(length=0)
    fig.colorbar(im, cax=ax_c).set_label("Wasserstein-2 distance between H0 diagrams")
    handles = [plt.Line2D([], [], marker="s", linestyle="", color=SECTOR_COLOURS[s], label=s) for s in SECTOR_ORDER if s in set(sectors[names])]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.08, 1.0), frameon=False, fontsize=8, title="sector", title_fontsize=8)
    ax.set_title(title, loc="left", fontsize=10)
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    E = pd.read_csv(TABLES / "university_persistence_distance_matrix_euclidean_H0_wasserstein2.csv", index_col=0)
    A = pd.read_csv(TABLES / "university_persistence_distance_matrix_angular_H0_wasserstein2.csv", index_col=0).loc[E.index, E.index]
    F = load_features(E.index)
    F.to_csv(TABLES / "university_ordering_features.csv")
    print(f"features for {len(F)} universities saved; IPEDS graduates available for {int(F.graduates_per_year.notna().sum())}")
    sectors = F["sector"]

    for metric, D in (("euclidean", E), ("angular", A)):
        base = f"University H0 diagrams, {metric} point metric, Wasserstein-2"
        # 1. clustering (as in the main figure) + sector strip
        order = [D.index[i] for i in leaves_list(linkage(squareform(D.to_numpy(), checks=False), method="average"))]
        draw(D, order, f"{base}: ordered by hierarchical clustering", FIG / f"heatmap_{metric}_by_clustering.png", sectors)
        # 2. vocational share, low -> high
        order = F.sort_values("vocational_share").index.tolist()
        draw(D, order, f"{base}: ordered by share of applied/vocational majors (low to high)", FIG / f"heatmap_{metric}_by_vocational_share.png",
             sectors, F["vocational_share"], "share of applied majors")
        # 3. sector blocks, clustered within each block
        order = []
        for s in SECTOR_ORDER:
            members = F.index[F.sector == s].tolist()
            if len(members) > 2:
                sub = D.loc[members, members]; members = [members[i] for i in leaves_list(linkage(squareform(sub.to_numpy(), checks=False), method="average"))]
            order += members
        draw(D, order, f"{base}: grouped by sector (clustered within sector)", FIG / f"heatmap_{metric}_by_sector.png", sectors)
        # 4. institution size, small -> large, only the institutions with IPEDS counts
        have = F.dropna(subset=["graduates_per_year"]).sort_values("graduates_per_year").index.tolist()
        draw(D, have, f"{base}: {len(have)} institutions with IPEDS graduate counts, ordered by graduates per year (small to large)",
             FIG / f"heatmap_{metric}_by_size.png", sectors, np.log10(F["graduates_per_year"]), "log10 graduates / year")
        print(f"  {metric}: 4 heatmaps written to {FIG.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
