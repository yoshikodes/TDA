#!/usr/bin/env python3
"""Build basic Mapper graphs of Course-Skill Atlas curricula for several DBSCAN eps values.

Usage:
    python code/mapper.py

Outputs, one per eps value:
    results/mapper/html/mapper_eps_<eps>.html                (interactive, KeplerMapper)
    results/mapper/figures/mapper_eps_<eps>.png              (static, networkx + matplotlib)
    results/mapper/html/mapper_eps_<eps>_simplices.html      (same, with 2-simplices shaded)
    results/mapper/figures/mapper_eps_<eps>_simplices.png    (same, with 2-simplices shaded)
"""

import json
import sys
from itertools import takewhile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import kmapper as km

ROOT = Path(__file__).resolve().parents[1]
from placeholder_filter import drop_placeholder
DATA_DIR = ROOT / "Course_Skill_Atlas_data"
OUTPUT_DIR = ROOT / "results" / "mapper" / "html"
FIGURE_DIR = ROOT / "results" / "mapper" / "figures"

MIN_SYLLABI = 10
N_CUBES = 20
PERC_OVERLAP = 0.35
DBSCAN_EPS_VALUES = [1.2]        # add values here to redo the sweep that chose 1.2
DBSCAN_MIN_SAMPLES = 5
SIMPLEX_FILL = "#2a78d6"     # 2-simplex shading colour
SIMPLEX_ALPHA = 0.15


def read_table(stem: str) -> pd.DataFrame:
    """Read Course_Skill_Atlas_data/<stem>.csv, falling back to the gzipped CSV <stem>.gzip."""
    csv_path = DATA_DIR / f"{stem}.csv"
    if csv_path.exists():
        return pd.read_csv(csv_path, low_memory=False)
    gz_path = DATA_DIR / f"{stem}.gzip"
    if gz_path.exists():
        return pd.read_csv(gz_path, compression="gzip", low_memory=False)
    sys.exit(f"ERROR: neither {csv_path} nor {gz_path} exists.")


def ordered_subgraph(G: nx.Graph, nodes) -> nx.Graph:
    """Component subgraph whose nodes and edges are in sorted order.

    A networkx subgraph view iterates in the iteration order of the node set it was handed,
    and that order is not stable across processes. The layout routines read node order and
    betweenness sums over adjacency order, so rebuilding the component sorted keeps the
    figures and the betweenness values reproducible run to run.
    """
    H = nx.Graph()
    H.add_nodes_from(sorted(nodes))
    H.add_edges_from(sorted(tuple(sorted(e)) for e in G.subgraph(nodes).edges()))
    return H


def ring_layout(G: nx.Graph, center_radius: float = 13.0) -> dict:
    """Main component spread out in the centre; isolated pieces on concentric rings.

    A single spring layout gives this same shape but lets the ring of isolated pieces
    squeeze the main component until its nodes overlap. Here the main component gets
    its own Kamada-Kawai layout inside `center_radius`, and the smaller components are
    laid out locally and placed around it, largest first, on as many rings as needed.
    """
    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    main = ordered_subgraph(G, comps[0])
    if len(main) == 1:
        pos = {next(iter(main.nodes)): np.zeros(2)}
    else:
        pos = {n: np.asarray(xy) for n, xy in nx.kamada_kawai_layout(main, scale=center_radius).items()}

    pad = 1.0
    small = []
    for comp in comps[1:]:
        H = ordered_subgraph(G, comp)
        r = max(0.5, 0.6 * np.sqrt(len(H)))
        if len(H) == 1:
            local = {next(iter(H.nodes)): np.zeros(2)}
        elif len(H) >= 6:
            local = nx.kamada_kawai_layout(H, scale=r)
        else:
            local = nx.spring_layout(H, k=3 / np.sqrt(len(H)), iterations=300, seed=42, scale=r)
        small.append((r, local))

    ring_r = center_radius + 3 * pad
    i = 0
    while i < len(small):
        # Fill one ring: components take arc length 2r + pad each, until the circumference is used.
        ring, used, max_r = [], 0.0, 0.0
        while i < len(small) and used + 2 * small[i][0] + pad <= 2 * np.pi * ring_r:
            ring.append(small[i]); used += 2 * small[i][0] + pad; max_r = max(max_r, small[i][0]); i += 1
        if not ring:  # component too large for this ring; enlarge and retry
            ring_r += 2 * small[i][0]
            continue
        theta, spread = 0.0, 2 * np.pi / used  # spread items evenly over the full circle
        for r, local in ring:
            theta += (r + pad / 2) * spread
            cx, cy = ring_r * np.cos(theta), ring_r * np.sin(theta)
            for node, xy in local.items():
                pos[node] = np.asarray(xy) + [cx, cy]
            theta += (r + pad / 2) * spread
        ring_r += 2 * max_r + 2 * pad
    return pos


def find_triangles(G: nx.Graph) -> list:
    """All 2-simplices: triples of nodes that are pairwise connected."""
    cliques = takewhile(lambda c: len(c) <= 3, nx.enumerate_all_cliques(G))
    return [tuple(c) for c in cliques if len(c) == 3]


def inject_simplices(html_path: Path, triangles: list) -> None:
    """Append a script to a KeplerMapper page that shades each triangle as an SVG polygon.

    The polygons live in a layer inserted under the links inside the zoomable group `g`,
    and follow the nodes via a namespaced 'tick.simplices' listener, so the page's own
    layout, colours and interactions are untouched.
    """
    script = f"""
<script>
// 2-simplices (triangles of pairwise-connected nodes), shaded under the edges.
(function () {{
  var TRIANGLES = {json.dumps(triangles)};
  var layer = g.insert("g", ":first-child").attr("class", "simplices");
  var polys = layer.selectAll("polygon").data(TRIANGLES).join("polygon")
    .attr("fill", "{SIMPLEX_FILL}").attr("fill-opacity", {SIMPLEX_ALPHA})
    .attr("stroke", "none").style("pointer-events", "none");
  function update() {{
    var byName = {{}};
    nodes.forEach(function (n) {{ byName[n.name] = n; }});
    polys.attr("points", function (t) {{
      return t.map(function (k) {{
        var n = byName[k];
        return (n && n.x != null) ? n.x + "," + n.y : "0,0";
      }}).join(" ");
    }});
  }}
  simulation.on("tick.simplices", update);
  update();
}})();
</script>
"""
    html = html_path.read_text()
    if "</body>" not in html:
        sys.exit(f"ERROR: could not find </body> in {html_path} to inject the simplex layer.")
    html_path.write_text(html.replace("</body>", script + "</body>", 1))


def save_static_figure(G: nx.Graph, graph: dict, path: Path, title: str, triangles: list | None = None) -> None:
    """Static Mapper graph: uniform node size, color (log scale) = curricula count.
    If `triangles` is given, each one is shaded as a light 2-simplex under edges and nodes."""
    counts = np.array([len(graph["nodes"][n]) for n in G.nodes], dtype=float)
    sizes = 120  # uniform; curricula count is carried by color only

    pos = ring_layout(G)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "blues_trunc", plt.get_cmap("Blues")(np.linspace(0.3, 1.0, 256)))
    norm = matplotlib.colors.LogNorm(vmin=counts.min(), vmax=counts.max())

    fig, ax = plt.subplots(figsize=(16, 14), dpi=200)
    if triangles:
        ax.add_collection(PolyCollection([[pos[n] for n in t] for t in triangles],
                                         facecolors=SIMPLEX_FILL, alpha=SIMPLEX_ALPHA,
                                         edgecolors="none", zorder=0))
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#c3c2b7", width=0.6, alpha=0.8)
    sc = nx.draw_networkx_nodes(G, pos, ax=ax, node_size=sizes, node_color=counts, cmap=cmap,
                                edgecolors="white", linewidths=0.6, alpha=0.95)
    sc.set_norm(norm)
    cbar = fig.colorbar(sc, ax=ax, shrink=0.5, pad=0.01)
    cbar.set_label("curricula in node (log scale)")
    cbar.outline.set_visible(False)
    extra = f", {len(triangles)} shaded 2-simplices" if triangles else ""
    ax.set_title(f"{title}: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges, "
                 f"{nx.number_connected_components(G)} components{extra} (color = curricula in node)", loc="left")
    ax.set_aspect("equal")
    ax.set_axis_off()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    # 1-2. Load and merge on id.
    meta = read_table("institution_fos_year")
    abilities = read_table("abilities_scores")
    if "id" not in meta.columns or "id" not in abilities.columns:
        sys.exit(f"ERROR: 'id' column missing.\n"
                 f"institution columns: {list(meta.columns)}\n"
                 f"abilities columns: {list(abilities.columns)}")
    df = meta.merge(abilities, on="id", how="inner")
    df = drop_placeholder(df, abilities)
    print(f"Rows loaded (after merge on id): {len(df)}")

    # 3-4. Year range: latest 5 years available.
    if "year" not in df.columns:
        sys.exit(f"ERROR: 'year' column missing. Columns: {list(df.columns)}")
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    min_year, max_year = int(df["year"].min()), int(df["year"].max())
    print(f"Year range in dataset: {min_year}-{max_year}")
    year_lo, year_hi = max_year - 4, max_year
    df = df[(df["year"] >= year_lo) & (df["year"] <= year_hi)]

    # 5. Syllabus-count filter.
    if "syllabi_cnt" not in df.columns:
        sys.exit(f"ERROR: 'syllabi_cnt' column not found. Columns: {list(df.columns)}")
    df = df[pd.to_numeric(df["syllabi_cnt"], errors="coerce") >= MIN_SYLLABI]

    # 6-7. Ability features; drop rows with missing values.
    feature_cols = [c for c in abilities.columns if c != "id"]
    df = df.dropna(subset=feature_cols).reset_index(drop=True)
    print(f"Rows after filtering: {len(df)}")
    print(f"Year range used: {year_lo}-{year_hi}")
    if len(df) == 0:
        sys.exit("ERROR: no rows left after filtering.")

    # 8-9. Standardize and build the PCA-2 lens once; only eps changes below.
    X = StandardScaler().fit_transform(df[feature_cols].to_numpy(dtype=float))
    mapper = km.KeplerMapper(verbose=0)
    lens = mapper.fit_transform(X, projection=PCA(n_components=2, random_state=0))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    # 10-11. One Mapper graph, HTML and PNG per DBSCAN eps value.
    for eps in DBSCAN_EPS_VALUES:
        graph = mapper.map(
            lens, X,
            cover=km.Cover(n_cubes=N_CUBES, perc_overlap=PERC_OVERLAP),
            clusterer=DBSCAN(eps=eps, min_samples=DBSCAN_MIN_SAMPLES),
        )
        G = km.adapter.to_nx(graph)
        print(f"\neps = {eps}")
        print(f"  Mapper nodes: {G.number_of_nodes()}")
        print(f"  Mapper edges: {G.number_of_edges()}")
        print(f"  Connected components: {nx.number_connected_components(G)}")
        if G.number_of_nodes() == 0:
            print("  No nodes produced; skipping outputs for this eps.")
            continue

        title = f"Course-Skill Atlas Simple Mapper Diagram (eps={eps})"
        html_path = OUTPUT_DIR / f"mapper_eps_{eps}.html"
        mapper.visualize(graph, path_html=str(html_path), title=title)
        print(f"  Saved: {html_path.relative_to(ROOT)}")

        png_path = FIGURE_DIR / f"mapper_eps_{eps}.png"
        save_static_figure(G, graph, png_path, title)
        print(f"  Saved: {png_path.relative_to(ROOT)}")

        # Simplex-shaded versions: same graph and layout, triangles filled underneath.
        triangles = find_triangles(G)
        print(f"  2-simplices (triangles): {len(triangles)}")
        s_title = f"{title}, 2-simplices shaded"
        s_html = OUTPUT_DIR / f"mapper_eps_{eps}_simplices.html"
        mapper.visualize(graph, path_html=str(s_html), title=s_title)
        inject_simplices(s_html, triangles)
        print(f"  Saved: {s_html.relative_to(ROOT)}")
        s_png = FIGURE_DIR / f"mapper_eps_{eps}_simplices.png"
        save_static_figure(G, graph, s_png, s_title, triangles=triangles)
        print(f"  Saved: {s_png.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
