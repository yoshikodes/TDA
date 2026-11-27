#!/usr/bin/env python3
"""O*NET career-flexibility of Mapper nodes (eps = 1.2) via neighbour-density radius curves.

Usage:
    python code/career_radius.py

For each Mapper node the mean 52-ability profile (node centroid) is compared with every
O*NET occupation's 52-ability Importance profile. Both are row-standardized (own mean and
std removed) so only profile shape matters, then cosine distance is taken. Sorting the
910 occupation distances gives a radius curve: the distance needed to reach 0.5%, 1%,
1.5%, ..., 20%, 25%, 30%, 40%, 50% of all occupations. Lower radius = more career-flexible.

Writes:
    results/career/tables/onet_radius_curve_eps_1.2.csv          (one column per percentage)
    results/career/tables/top_onet_flexible_nodes_eps_1.2.csv
    results/career/html/mapper_onet_radius_eps_1.2.html          (colour = mean_radius_1_to_20pct)
    results/career/figures/mapper_onet_radius_eps_1.2.png
    results/career/html/mapper_onet_radius_<p>pct_eps_1.2.html   (colour = radius at p%, key percentages)
    results/career/figures/mapper_onet_radius_<p>pct_eps_1.2.png
"""

import html as html_lib
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import kmapper as km

ROOT = Path(__file__).resolve().parents[1]
from placeholder_filter import drop_placeholder
from mapper import ring_layout          # same static layout as the other figures

DATA_DIR = ROOT / "Course_Skill_Atlas_data"
ONET_ABILITIES = ROOT / "ONET_data" / "abilities.csv"
OUT_DIR = ROOT / "results" / "career"
CURVE_CSV = OUT_DIR / "tables" / "onet_radius_curve_eps_1.2.csv"
TOP_CSV = OUT_DIR / "tables" / "top_onet_flexible_nodes_eps_1.2.csv"
OUT_HTML = OUT_DIR / "html" / "mapper_onet_radius_eps_1.2.html"
OUT_PNG = OUT_DIR / "figures" / "mapper_onet_radius_eps_1.2.png"
DIAGRAM_PERCENTS = [1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 50.0]   # one extra diagram pair per value

MIN_SYLLABI = 10
N_CUBES = 20
PERC_OVERLAP = 0.35
DBSCAN_EPS = 1.2
DBSCAN_MIN_SAMPLES = 5

PERCENTS = [round(p, 1) for p in np.arange(0.5, 20.01, 0.5)] + [25.0, 30.0, 40.0, 50.0]
MEAN_RANGE = [p for p in PERCENTS if 1.0 <= p <= 20.0]     # mean_radius_1_to_20pct
SOC_GROUP_TARGETS = [3, 5, 10]
TOP_OCC = 10
TOP_FLEXIBLE_N = 25
TOP_FLEXIBLE_MIN_SIZE = 10
COLOR_COL = "mean_radius_1_to_20pct"
TITLE = f"Course-Skill Atlas Mapper Diagram (eps={DBSCAN_EPS}), coloured by O*NET career radius"


def colour_label(col: str) -> str:
    """Human-readable description of a colour column."""
    if col == COLOR_COL:
        return "mean cosine distance to reach 1-20% of O*NET occupations"
    return f"cosine distance to reach {col[len('radius_'):-len('pct')]}% of O*NET occupations"


# --------------------------------------------------------------------------- #
# Data and Mapper (identical preprocessing to the other scripts)
# --------------------------------------------------------------------------- #

def read_table(stem: str) -> pd.DataFrame:
    csv_path = DATA_DIR / f"{stem}.csv"
    if csv_path.exists():
        return pd.read_csv(csv_path, low_memory=False)
    gz_path = DATA_DIR / f"{stem}.gzip"
    if gz_path.exists():
        return pd.read_csv(gz_path, compression="gzip", low_memory=False)
    sys.exit(f"ERROR: neither {csv_path} nor {gz_path} exists.")


def load_filtered_data():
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
    print(f"Rows after filtering: {len(df)}")
    print(f"Year range used: {year_lo}-{year_hi}")
    if len(df) == 0:
        sys.exit("ERROR: no rows left after filtering.")
    return df, feature_cols


def build_mapper(df: pd.DataFrame, feature_cols: list):
    X = StandardScaler().fit_transform(df[feature_cols].to_numpy(dtype=float))
    mapper = km.KeplerMapper(verbose=0)
    lens = mapper.fit_transform(X, projection=PCA(n_components=2, random_state=0))
    graph = mapper.map(lens, X, cover=km.Cover(n_cubes=N_CUBES, perc_overlap=PERC_OVERLAP),
                       clusterer=DBSCAN(eps=DBSCAN_EPS, min_samples=DBSCAN_MIN_SAMPLES))
    return mapper, graph


# --------------------------------------------------------------------------- #
# O*NET
# --------------------------------------------------------------------------- #

def load_onet_occupations(feature_cols: list) -> pd.DataFrame:
    """One row per occupation: code, title, then the 52 Importance ability values."""
    if not ONET_ABILITIES.exists():
        sys.exit(f"ERROR: {ONET_ABILITIES} not found.")
    onet = pd.read_csv(ONET_ABILITIES, low_memory=False)
    needed = ["O*NET-SOC Code", "Title", "Element Name", "Scale ID", "Data Value"]
    missing = [c for c in needed if c not in onet.columns]
    if missing:
        sys.exit(f"ERROR: O*NET abilities file missing columns {missing}. Columns: {list(onet.columns)}")
    im = onet[onet["Scale ID"] == "IM"]
    onet_names = set(im["Element Name"].unique())
    not_in_onet = sorted(set(feature_cols) - onet_names)
    not_in_csa = sorted(onet_names - set(feature_cols))
    if not_in_onet or not_in_csa:
        sys.exit("ERROR: ability names do not match.\n"
                 f"  In Course-Skill Atlas but not O*NET: {not_in_onet}\n"
                 f"  In O*NET but not Course-Skill Atlas: {not_in_csa}")
    wide = im.pivot_table(index=["O*NET-SOC Code", "Title"], columns="Element Name",
                          values="Data Value", aggfunc="mean")
    wide = wide[feature_cols].dropna().reset_index()
    print(f"O*NET occupations with complete ability profiles: {len(wide)}")
    return wide


def row_standardize(M: np.ndarray) -> np.ndarray:
    M = M - M.mean(axis=1, keepdims=True)
    sd = M.std(axis=1, keepdims=True)
    sd[sd == 0] = 1.0
    return M / sd


def cosine_distance_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    An = A / np.linalg.norm(A, axis=1, keepdims=True)
    Bn = B / np.linalg.norm(B, axis=1, keepdims=True)
    return 1.0 - An @ Bn.T


# --------------------------------------------------------------------------- #
# Radius curves
# --------------------------------------------------------------------------- #

def pct_col(p: float) -> str:
    return f"radius_{p:g}pct"


def compute_radius_curves(df: pd.DataFrame, feature_cols: list, graph: dict) -> pd.DataFrame:
    node_ids = list(graph["nodes"].keys())
    occ = load_onet_occupations(feature_cols)
    codes = occ["O*NET-SOC Code"].to_numpy()
    titles = occ["Title"].to_numpy()
    groups = np.array([c[:2] for c in codes])                 # broad SOC group = first two digits
    n_occ = len(occ)
    occ_profiles = row_standardize(occ[feature_cols].to_numpy(dtype=float))

    raw = df[feature_cols].to_numpy(dtype=float)
    members = {n: np.asarray(graph["nodes"][n], dtype=int) for n in node_ids}
    centroids = row_standardize(np.vstack([raw[members[n]].mean(axis=0) for n in node_ids]))
    dist = cosine_distance_matrix(centroids, occ_profiles)   # nodes x occupations

    # k-th closest occupation needed to reach p% of all occupations (at least 1).
    k_for_pct = {p: max(1, int(np.ceil(p / 100.0 * n_occ))) for p in PERCENTS}

    rows = []
    for i, n in enumerate(node_ids):
        order = np.argsort(dist[i])
        sorted_d = dist[i, order]
        rec = {"node_id": n, "node_size": len(members[n]),
               "top_fields_in_node": "; ".join(f"{f}:{c}" for f, c in
                                               Counter(df["field_name"].iloc[members[n]]).most_common(5))}
        for p in PERCENTS:
            rec[pct_col(p)] = float(sorted_d[k_for_pct[p] - 1])
        rec["mean_radius_1_to_20pct"] = float(np.mean([rec[pct_col(p)] for p in MEAN_RANGE]))
        rec["career_radius_5pct"] = rec[pct_col(5.0)]
        rec["career_radius_10pct"] = rec[pct_col(10.0)]
        # Radius at which the sorted occupations first span k distinct SOC groups.
        seen, first_reach = set(), {}
        for rank, j in enumerate(order):
            seen.add(groups[j])
            for k in SOC_GROUP_TARGETS:
                if k not in first_reach and len(seen) >= k:
                    first_reach[k] = float(sorted_d[rank])
            if len(first_reach) == len(SOC_GROUP_TARGETS):
                break
        for k in SOC_GROUP_TARGETS:
            rec[f"radius_to_{k}_SOC_groups"] = first_reach.get(k, np.nan)
        top = order[:TOP_OCC]
        rec["top_10_closest_occupations"] = "; ".join(
            f"{titles[j]} ({codes[j]}, {dist[i, j]:.4f})" for j in top)
        rows.append(rec)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Diagrams
# --------------------------------------------------------------------------- #

def colour_scale(values: np.ndarray):
    """Viridis: LOW radius (more career-flexible) = dark purple, HIGH radius (less flexible) = yellow."""
    cmap = plt.get_cmap("viridis")
    norm = matplotlib.colors.Normalize(vmin=float(values.min()), vmax=float(values.max()))
    return cmap, norm


def save_png(G: nx.Graph, graph: dict, table: pd.DataFrame, path: Path, color_col: str = COLOR_COL) -> None:
    nodes = list(G.nodes)
    t = table.set_index("node_id").loc[nodes]
    counts = np.array([len(graph["nodes"][n]) for n in nodes], dtype=float)
    values = t[color_col].to_numpy(dtype=float)
    root = np.sqrt(counts)
    span = root.max() - root.min()
    sizes = 80 + 420 * ((root - root.min()) / span if span > 0 else np.zeros_like(root))
    cmap, norm = colour_scale(values)

    pos = ring_layout(G)
    fig, ax = plt.subplots(figsize=(16, 14), dpi=200)
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#c3c2b7", width=0.6, alpha=0.8)
    sc = nx.draw_networkx_nodes(G, pos, ax=ax, node_size=sizes, node_color=values, cmap=cmap,
                                edgecolors="white", linewidths=0.6, alpha=0.95)
    sc.set_norm(norm)
    cbar = fig.colorbar(sc, ax=ax, shrink=0.5, pad=0.01)
    cbar.set_label(f"{color_col} ({colour_label(color_col)})")
    cbar.outline.set_visible(False)
    cbar.ax.text(0.5, -0.02, "lower = more career-flexible (purple)", transform=cbar.ax.transAxes,
                 ha="center", va="top", fontsize=9)
    cbar.ax.text(0.5, 1.02, "higher = less career-flexible (yellow)", transform=cbar.ax.transAxes,
                 ha="center", va="bottom", fontsize=9)
    ax.set_title(f"{TITLE}: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges "
                 f"(size = curricula in node; purple = lower radius = more career-flexible, yellow = less)", loc="left")
    ax.set_aspect("equal")
    ax.set_axis_off()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def save_html(mapper: km.KeplerMapper, graph: dict, table: pd.DataFrame, path: Path,
              color_col: str = COLOR_COL) -> None:
    """KeplerMapper page recoloured by mean radius, with a radius panel added to the tooltip.

    Node fill is fixed per node id via CSS; set_focus_node is wrapped to prepend the panel;
    the sidebar colour-function label is corrected and the row-number histograms hidden;
    a gradient legend is added. Layout and interactivity are KeplerMapper's own.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    mapper.visualize(graph, path_html=str(path), title=TITLE)

    t = table.set_index("node_id")
    values = t[color_col].to_numpy(dtype=float)
    cmap, norm = colour_scale(values)
    colour = {n: matplotlib.colors.to_hex(cmap(norm(v))) for n, v in t[color_col].items()}
    stops = ", ".join(f"{matplotlib.colors.to_hex(cmap(x))} {x*100:.0f}%" for x in np.linspace(0, 1, 6))

    info = {}
    for n, r in t.iterrows():
        occs = "".join(f"<li>{html_lib.escape(o)}</li>" for o in str(r["top_10_closest_occupations"]).split("; "))
        info[n] = (f"<h2>O*NET career radius</h2>"
                   f"<p><b>node_id:</b> {html_lib.escape(n)}<br><b>node_size:</b> {int(r['node_size'])}</p>"
                   f"<p><b>top fields:</b> {html_lib.escape(str(r['top_fields_in_node']))}</p>"
                   f"<p><b>career_radius_5pct:</b> {r['career_radius_5pct']:.4f}<br>"
                   f"<b>career_radius_10pct:</b> {r['career_radius_10pct']:.4f}<br>"
                   f"<b>mean_radius_1_to_20pct:</b> {r['mean_radius_1_to_20pct']:.4f}<br>"
                   + (f"<b>{color_col} (node colour):</b> {r[color_col]:.4f}<br>" if color_col != COLOR_COL else "")
                   + f"<span style='opacity:.7'>(lower = more career-flexible)</span></p>"
                   f"<p><b>closest occupations (title, code, distance):</b></p><ol>{occs}</ol><hr>")

    css_rules = "\n".join(f"#node-{n} .circle {{ fill: {c} !important; }}" for n, c in colour.items())
    block = f"""
<style>
/* node fill = {color_col} */
{css_rules}
#onet_radius_info {{ margin-bottom: 12px; }}
#onet_radius_info ol {{ padding-left: 1.4em; margin: 4px 0; }}
#onet_radius_legend {{ position: fixed; left: 12px; bottom: 12px; background: rgba(255,255,255,0.92);
  color: #111; padding: 8px 10px; border-radius: 6px; font: 12px sans-serif; z-index: 1000; width: 220px; }}
#onet_radius_legend .bar {{ height: 12px; border-radius: 3px; margin: 6px 0 2px 0;
  background: linear-gradient(to right, {stops}); }}
#onet_radius_legend .ends {{ display: flex; justify-content: space-between; }}
#tooltip_content .histogram-wrapper, #meta_content .histogram {{ display: none; }}
</style>
<script>
(function () {{
  var INFO = {json.dumps(info)};
  var original_set_focus_node = set_focus_node;
  set_focus_node = function (d) {{
    original_set_focus_node(d);
    var details = d3.select('#tooltip_content_focus_node .details');
    var box = details.select('#onet_radius_info');
    if (box.empty()) {{ box = details.insert('div', ':first-child').attr('id', 'onet_radius_info'); }}
    box.html((d != null && INFO[d.name]) ? INFO[d.name] : '');
  }};
  d3.selectAll('#meta_content h3').each(function () {{
    var h = d3.select(this);
    if (h.text().trim() === 'Color function') {{ d3.select(this.nextElementSibling).text('{color_col} (lower = more career-flexible)'); }}
    if (h.text().trim() === 'Node Color Function') {{ d3.select(this.nextElementSibling).text('per node (see legend)'); }}
  }});
  var lg = d3.select('body').append('div').attr('id', 'onet_radius_legend');
  lg.append('div').style('font-weight', 'bold').text('{color_col}');
  lg.append('div').attr('class', 'bar');
  var ends = lg.append('div').attr('class', 'ends');
  ends.append('span').text('{values.min():.3f} more flexible (purple)');
  ends.append('span').text('{values.max():.3f} less flexible (yellow)');
}})();
</script>
"""
    page = path.read_text()
    if "</body>" not in page:
        sys.exit(f"ERROR: could not find </body> in {path}.")
    path.write_text(page.replace("</body>", block + "</body>", 1))


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main() -> None:
    df, feature_cols = load_filtered_data()
    mapper, graph = build_mapper(df, feature_cols)
    G = km.adapter.to_nx(graph)
    print(f"Mapper nodes: {G.number_of_nodes()}")
    print(f"Mapper edges: {G.number_of_edges()}")

    table = compute_radius_curves(df, feature_cols, graph)
    CURVE_CSV.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(CURVE_CSV, index=False)
    print(f"Saved: {CURVE_CSV.relative_to(ROOT)}")

    top = (table[table["node_size"] >= TOP_FLEXIBLE_MIN_SIZE]
           .sort_values(COLOR_COL).head(TOP_FLEXIBLE_N)
           [["node_id", "node_size", "top_fields_in_node", "mean_radius_1_to_20pct", "career_radius_5pct",
             "career_radius_10pct", "radius_to_3_SOC_groups", "radius_to_5_SOC_groups",
             "radius_to_10_SOC_groups", "top_10_closest_occupations"]])
    top.to_csv(TOP_CSV, index=False)
    print(f"Saved: {TOP_CSV.relative_to(ROOT)} (top {len(top)} nodes with node_size >= {TOP_FLEXIBLE_MIN_SIZE}, "
          f"lowest {COLOR_COL})")
    print(f"Most flexible node: {top.iloc[0]['node_id']} ({COLOR_COL} = {top.iloc[0][COLOR_COL]:.4f})")

    save_html(mapper, graph, table, OUT_HTML)
    print(f"Saved: {OUT_HTML.relative_to(ROOT)}")
    save_png(G, graph, table, OUT_PNG)
    print(f"Saved: {OUT_PNG.relative_to(ROOT)}")

    # One diagram pair per key percentage, coloured by the radius at that percentage.
    for pct in DIAGRAM_PERCENTS:
        col = pct_col(pct)
        html_path = OUT_DIR / "html" / f"mapper_onet_radius_{pct:g}pct_eps_1.2.html"
        png_path = OUT_DIR / "figures" / f"mapper_onet_radius_{pct:g}pct_eps_1.2.png"
        save_html(mapper, graph, table, html_path, color_col=col)
        save_png(G, graph, table, png_path, color_col=col)
        print(f"Saved: {html_path.relative_to(ROOT)} and {png_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
