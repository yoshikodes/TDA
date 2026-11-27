#!/usr/bin/env python3
"""Bridge-node analysis of the Course-Skill Atlas Mapper graph at DBSCAN eps = 1.2.

Usage:
    python code/bridge.py

Rebuilds the Mapper graph from the data (the saved HTML pages do not carry row
membership). In every connected component with at least MIN_COMPONENT_NODES Mapper
nodes, betweenness centrality is computed inside the component and the top 20% of
eligible nodes (node_size >= 10), at least one per component, are marked as bridges.
Writes:
    results/bridge/tables/bridge_nodes_eps_1.2.csv
    results/bridge/tables/bridge_disciplines_eps_1.2.csv
    results/bridge/figures/bridge_nodes_eps_1.2.png   (Mapper graph, bridge nodes outlined in red)
    results/bridge/html/bridge_nodes_eps_1.2.html     (KeplerMapper page, bridge nodes outlined in red)
"""

import sys
from collections import Counter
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
BRIDGE_DIR = ROOT / "results" / "bridge"
NODES_CSV = BRIDGE_DIR / "tables" / "bridge_nodes_eps_1.2.csv"
FIELDS_CSV = BRIDGE_DIR / "tables" / "bridge_disciplines_eps_1.2.csv"
BRIDGE_PNG = BRIDGE_DIR / "figures" / "bridge_nodes_eps_1.2.png"
BRIDGE_HTML = BRIDGE_DIR / "html" / "bridge_nodes_eps_1.2.html"
BRIDGE_RED = "#d03b3b"

from mapper import ordered_subgraph, ring_layout, find_triangles, inject_simplices, SIMPLEX_FILL, SIMPLEX_ALPHA
BRIDGE_PNG_SIMPLICES = BRIDGE_DIR / "figures" / "bridge_nodes_eps_1.2_simplices.png"
BRIDGE_HTML_SIMPLICES = BRIDGE_DIR / "html" / "bridge_nodes_eps_1.2_simplices.html"

MIN_SYLLABI = 10
N_CUBES = 20
PERC_OVERLAP = 0.35
DBSCAN_EPS = 1.2
DBSCAN_MIN_SAMPLES = 5

MIN_COMPONENT_NODES = 5             # components smaller than this are not searched
BRIDGE_MIN_NODE_SIZE = 10
BRIDGE_TOP_FRACTION = 0.20          # top 20% betweenness among eligible nodes, per component
EXAMPLE_COLS = ["institution_name", "field_name", "year", "syllabi_cnt", "city", "state_code", "sector"]


def read_table(stem: str) -> pd.DataFrame:
    """Read Course_Skill_Atlas_data/<stem>.csv, falling back to the gzipped CSV <stem>.gzip."""
    csv_path = DATA_DIR / f"{stem}.csv"
    if csv_path.exists():
        return pd.read_csv(csv_path, low_memory=False)
    gz_path = DATA_DIR / f"{stem}.gzip"
    if gz_path.exists():
        return pd.read_csv(gz_path, compression="gzip", low_memory=False)
    sys.exit(f"ERROR: neither {csv_path} nor {gz_path} exists.")


def load_filtered_data():
    """Steps 1-9: load, merge, filter to latest 5 years and syllabi_cnt >= 10, standardize."""
    meta = read_table("institution_fos_year")
    abilities = read_table("abilities_scores")
    if "id" not in meta.columns or "id" not in abilities.columns:
        sys.exit(f"ERROR: 'id' column missing.\ninstitution columns: {list(meta.columns)}\n"
                 f"abilities columns: {list(abilities.columns)}")
    df = meta.merge(abilities, on="id", how="inner")
    df = drop_placeholder(df, abilities)
    if "year" not in df.columns:
        sys.exit(f"ERROR: 'year' column missing. Columns: {list(df.columns)}")
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    min_year, max_year = int(df["year"].min()), int(df["year"].max())
    print(f"Year range in dataset: {min_year}-{max_year}")
    year_lo, year_hi = max_year - 4, max_year
    df = df[(df["year"] >= year_lo) & (df["year"] <= year_hi)]

    if "syllabi_cnt" not in df.columns:
        sys.exit(f"ERROR: 'syllabi_cnt' column not found. Columns: {list(df.columns)}")
    df = df[pd.to_numeric(df["syllabi_cnt"], errors="coerce") >= MIN_SYLLABI]

    feature_cols = [c for c in abilities.columns if c != "id"]
    # Reset index so Mapper member indices (positions in X) line up with df rows.
    df = df.dropna(subset=feature_cols).reset_index(drop=True)
    print(f"Rows after filtering: {len(df)}")
    print(f"Year range used: {year_lo}-{year_hi}")
    if len(df) == 0:
        sys.exit("ERROR: no rows left after filtering.")

    X = StandardScaler().fit_transform(df[feature_cols].to_numpy(dtype=float))
    return df, X


def build_mapper_graph(X: np.ndarray):
    """Step 10: KeplerMapper with PCA-2 lens and the fixed cover/cluster parameters."""
    mapper = km.KeplerMapper(verbose=0)
    lens = mapper.fit_transform(X, projection=PCA(n_components=2, random_state=0))
    graph = mapper.map(
        lens, X,
        cover=km.Cover(n_cubes=N_CUBES, perc_overlap=PERC_OVERLAP),
        clusterer=DBSCAN(eps=DBSCAN_EPS, min_samples=DBSCAN_MIN_SAMPLES),
    )
    return mapper, graph


def save_bridge_figure(G: nx.Graph, graph: dict, bridge_ids: list, path: Path,
                       triangles: list | None = None) -> None:
    """Same drawing as the eps sweep figures, with bridge nodes outlined in red.
    If `triangles` is given, each 2-simplex is shaded lightly under edges and nodes."""
    nodes = list(G.nodes)
    counts = np.array([len(graph["nodes"][n]) for n in nodes], dtype=float)
    is_bridge = np.array([n in set(bridge_ids) for n in nodes])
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
    # Non-bridge nodes: thin white outline. Bridge nodes: same fill, red outline on top.
    sc = nx.draw_networkx_nodes(G, pos, nodelist=[n for n, b in zip(nodes, is_bridge) if not b], ax=ax,
                                node_size=120, node_color=counts[~is_bridge], cmap=cmap,
                                edgecolors="white", linewidths=0.6, alpha=0.95)
    sc.set_norm(norm)
    if is_bridge.any():
        sb = nx.draw_networkx_nodes(G, pos, nodelist=[n for n, b in zip(nodes, is_bridge) if b], ax=ax,
                                    node_size=150, node_color=counts[is_bridge], cmap=cmap,
                                    edgecolors=BRIDGE_RED, linewidths=2.2, alpha=1.0)
        sb.set_norm(norm)
    cbar = fig.colorbar(sc, ax=ax, shrink=0.5, pad=0.01)
    cbar.set_label("curricula in node (log scale)")
    cbar.outline.set_visible(False)
    ax.scatter([], [], s=150, facecolors="none", edgecolors=BRIDGE_RED, linewidths=2.2,
               label=f"bridge node (n={len(bridge_ids)})")
    ax.legend(loc="upper right", frameon=False)
    extra = f", {len(triangles)} shaded 2-simplices" if triangles else ""
    ax.set_title(f"Course-Skill Atlas Mapper Diagram (eps={DBSCAN_EPS}), bridge nodes outlined in red: "
                 f"{G.number_of_nodes()} nodes, {G.number_of_edges()} edges{extra}", loc="left")
    ax.set_aspect("equal")
    ax.set_axis_off()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def save_bridge_html(mapper: km.KeplerMapper, graph: dict, bridge_ids: list, path: Path,
                     triangles: list | None = None) -> None:
    """KeplerMapper page with a small CSS block that outlines bridge nodes in red.

    Each node is rendered as <g id="node-<name>"><path class="circle">, so a stylesheet
    keyed on those ids changes only the outline; layout, colours and interactivity are untouched.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    title = f"Course-Skill Atlas Mapper Diagram (eps={DBSCAN_EPS}), bridge nodes outlined in red"
    if triangles is not None:
        title += ", 2-simplices shaded"
    mapper.visualize(graph, path_html=str(path), title=title)
    selectors = ",\n".join(f"#node-{n} .circle" for n in bridge_ids)
    css = (f"\n<style>\n/* bridge nodes: red outline */\n{selectors} {{\n"
           f"  stroke: {BRIDGE_RED} !important;\n  stroke-opacity: 1 !important;\n"
           f"  stroke-width: 6px !important;\n}}\n</style>\n")
    html = path.read_text()
    marker = "</body>"
    if marker not in html:
        sys.exit("ERROR: could not find </body> in the KeplerMapper HTML to inject the bridge style.")
    path.write_text(html.replace(marker, css + marker, 1))
    if triangles is not None:
        inject_simplices(path, triangles)


def format_examples(rows: pd.DataFrame) -> str:
    """Render example curricula as 'col=value, col=value' entries joined by ' || '."""
    cols = [c for c in EXAMPLE_COLS if c in rows.columns]
    return " || ".join(", ".join(f"{c}={r[c]}" for c in cols) for _, r in rows.iterrows())


def main() -> None:
    df, X = load_filtered_data()

    mapper, graph = build_mapper_graph(X)
    G = km.adapter.to_nx(graph)
    print(f"Mapper nodes: {G.number_of_nodes()}")
    print(f"Mapper edges: {G.number_of_edges()}")
    if G.number_of_nodes() == 0:
        sys.exit("ERROR: Mapper produced no nodes.")

    # Steps 12-14: per-component betweenness and bridge selection.
    members = {n: np.asarray(graph["nodes"][n], dtype=int) for n in G.nodes}
    components = sorted(nx.connected_components(G), key=len, reverse=True)
    considered = [c for c in components if len(c) >= MIN_COMPONENT_NODES]
    print(f"Connected components: {len(components)} total, "
          f"{len(considered)} with >= {MIN_COMPONENT_NODES} nodes")

    node_rows, bridge_ids = [], []
    for comp_id, comp in enumerate(considered):
        H = ordered_subgraph(G, comp)
        betweenness = nx.betweenness_centrality(H, normalized=True)
        eligible = [n for n in H.nodes if len(members[n]) >= BRIDGE_MIN_NODE_SIZE]
        if not eligible:
            continue
        # Top 20% of eligible nodes by betweenness, and always at least the top one.
        # Ties in betweenness are exact (identical path counts), so order them by node id (ascending)
        # to make selection deterministic and identical across scripts.
        k = max(1, int(np.ceil(BRIDGE_TOP_FRACTION * len(eligible))))
        chosen = sorted(eligible, key=lambda n: (-betweenness[n], n))[:k]
        for n in chosen:
            rows = df.iloc[members[n]]
            node_rows.append({
                "component_id": comp_id,
                "component_size": H.number_of_nodes(),
                "node_id": n,
                "node_size": len(members[n]),
                "degree": H.degree[n],
                "betweenness": betweenness[n],
                "top_5_fields_with_counts": "; ".join(
                    f"{f}:{c}" for f, c in Counter(rows["field_name"]).most_common(5)),
                "top_10_example_curricula": format_examples(rows.head(10)),
            })
        bridge_ids.extend(chosen)
    print(f"Bridge nodes found: {len(bridge_ids)} across "
          f"{len({r['component_id'] for r in node_rows})} components")

    # Step 15a: bridge node table.
    nodes_out = (pd.DataFrame(node_rows, columns=["component_id", "component_size", "node_id", "node_size",
                                                  "degree", "betweenness", "top_5_fields_with_counts",
                                                  "top_10_example_curricula"])
                 .sort_values(["component_id", "betweenness"], ascending=[True, False]))
    NODES_CSV.parent.mkdir(parents=True, exist_ok=True)
    nodes_out.to_csv(NODES_CSV, index=False)
    print(f"Saved: {NODES_CSV.relative_to(ROOT)}")

    # Step 15b: bridge disciplines, ranked by how often a field appears in bridge nodes.
    # A curriculum sitting in several bridge nodes (cover overlap) is counted once.
    bridge_row_idx = (np.unique(np.concatenate([members[n] for n in bridge_ids]))
                      if bridge_ids else np.array([], dtype=int))
    in_bridge = pd.Series(False, index=df.index)
    in_bridge.iloc[bridge_row_idx] = True
    nodes_per_field = Counter()
    for n in bridge_ids:
        nodes_per_field.update(set(df["field_name"].iloc[members[n]]))
    fields = (df.assign(in_bridge=in_bridge)
                .groupby("field_name")
                .agg(total_curricula_count=("in_bridge", "size"),
                     curricula_in_bridge_nodes=("in_bridge", "sum"))
                .reset_index())
    fields["bridge_nodes_containing_field"] = fields["field_name"].map(nodes_per_field).fillna(0).astype(int)
    fields["bridge_rate"] = fields["curricula_in_bridge_nodes"] / fields["total_curricula_count"]
    fields = fields.sort_values(["curricula_in_bridge_nodes", "bridge_nodes_containing_field"],
                                ascending=False)
    fields.to_csv(FIELDS_CSV, index=False)
    print(f"Saved: {FIELDS_CSV.relative_to(ROOT)}")

    # Bridge-node diagrams: full Mapper graph with bridge nodes outlined in red.
    save_bridge_figure(G, graph, bridge_ids, BRIDGE_PNG)
    print(f"Saved: {BRIDGE_PNG.relative_to(ROOT)}")
    save_bridge_html(mapper, graph, bridge_ids, BRIDGE_HTML)
    print(f"Saved: {BRIDGE_HTML.relative_to(ROOT)}")
    triangles = find_triangles(G)
    save_bridge_figure(G, graph, bridge_ids, BRIDGE_PNG_SIMPLICES, triangles=triangles)
    print(f"Saved: {BRIDGE_PNG_SIMPLICES.relative_to(ROOT)}")
    save_bridge_html(mapper, graph, bridge_ids, BRIDGE_HTML_SIMPLICES, triangles=triangles)
    print(f"Saved: {BRIDGE_HTML_SIMPLICES.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
