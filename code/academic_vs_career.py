#!/usr/bin/env python3
"""Are academically flexible curriculum regions also career-flexible? Curriculum-level Mapper, eps sweep.

Usage:
    python code/academic_vs_career.py

One point = one curriculum row (university + major + year). Mapper: PCA-2 lens, n_cubes = 20,
perc_overlap = 0.35, DBSCAN(min_samples = 5) with eps in {1.1, 1.2, 1.3}.

Academic flexibility: betweenness centrality inside each connected component with >= 5 Mapper nodes,
expressed as a WITHIN-component percentile (bridge_percentile). Bridge nodes: node_size >= 10 and top
20% bridge_percentile in their component. All nodes are kept in the node tables.
Career flexibility: cosine distance between the row-standardized node centroid (mean of member
curricula, 52 abilities) and every row-standardized O*NET occupation importance profile. Career radius
at 18 percentages; mean_radius_1_to_20pct over 13 of them; percentile where lower radius = higher.

Writes, per eps (inside academic_vs_career/):
    results/academic_vs_career/tables/academic_vs_career_nodes_eps_<eps>.csv
    results/academic_vs_career/tables/spearman_by_career_radius_percent_eps_<eps>.csv
    results/academic_vs_career/figures/ + html/  bridge_vs_career_scatter_eps_<eps>, bridge_vs_nonbridge_career_boxplot_eps_<eps>,
                      mapper_career_flexibility_eps_<eps>
    bridge_career_comparison_summary_eps_<eps>.txt
and across eps: results/academic_vs_career/tables/mapper_eps_sensitivity_summary.csv
"""

import html as html_lib
import json
import sys
import warnings
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import kmapper as km

warnings.filterwarnings("ignore", message=".*encountered in matmul")   # spurious macOS Accelerate warnings

ROOT = Path(__file__).resolve().parents[1]
from placeholder_filter import drop_placeholder
from mapper import ordered_subgraph, ring_layout          # same static Mapper layout as the other folders

DATA_DIR = ROOT / "Course_Skill_Atlas_data"
ONET_ABILITIES = ROOT / "ONET_data" / "abilities.csv"
OUT = ROOT / "results" / "academic_vs_career"
TABLES, FIGURES, HTML = OUT / "tables", OUT / "figures", OUT / "html"

MIN_SYLLABI = 10
EPS_VALUES = [1.1, 1.2, 1.3]
N_CUBES, PERC_OVERLAP, DBSCAN_MIN_SAMPLES = 20, 0.35, 5
MIN_COMPONENT_NODES = 5
BRIDGE_MIN_NODE_SIZE = 10
BRIDGE_TOP_FRACTION = 0.20
HUGE_NODE_QUANTILE = 0.95
WEAK_BRIDGE_COUNT = 30                # fewer bridge nodes than this -> comparison flagged as weak
PERCENTS = [0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 7.5, 10, 12.5, 15, 17.5, 20, 25, 30, 40, 50]
MEAN_RANGE = [1, 1.5, 2, 2.5, 3, 4, 5, 7.5, 10, 12.5, 15, 17.5, 20]
TOP_OCC = 10
TOP_SHARE = 0.10
MAIN_CAREER = "career_flexibility_percentile_mean_1_to_20"
BRIDGE_COLOUR, OTHER_COLOUR = "#d03b3b", "#2a78d6"


def pct_tag(p: float) -> str:
    return f"{p:g}pct"


def eps_tag(eps: float) -> str:
    return f"eps_{eps:g}"


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #

def read_table(stem: str) -> pd.DataFrame:
    for name, comp in ((f"{stem}.csv", None), (f"{stem}.gzip", "gzip")):
        p = DATA_DIR / name
        if p.exists():
            return pd.read_csv(p, compression=comp, low_memory=False)
    sys.exit(f"ERROR: {DATA_DIR / stem}.csv (or .gzip) not found.")


def load_curricula():
    """Curriculum-level rows (university + major + year), filtered, index reset, globally standardized X."""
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
    df = df.dropna(subset=feature_cols).reset_index(drop=True)      # positions now match Mapper member indices
    print(f"Curriculum rows after filtering: {len(df)}  |  years {year_lo}-{year_hi}")
    if len(df) == 0:
        sys.exit("ERROR: no rows left after filtering.")
    X = StandardScaler().fit_transform(df[feature_cols].to_numpy(dtype=float))
    return df, feature_cols, X, (year_lo, year_hi)


# --------------------------------------------------------------------------- #
# O*NET
# --------------------------------------------------------------------------- #

def load_onet_occupations(feature_cols: list) -> pd.DataFrame:
    if not ONET_ABILITIES.exists():
        sys.exit(f"ERROR: {ONET_ABILITIES} not found.")
    onet = pd.read_csv(ONET_ABILITIES, low_memory=False)
    needed = ["O*NET-SOC Code", "Title", "Element Name", "Scale ID", "Data Value"]
    missing = [c for c in needed if c not in onet.columns]
    if missing:
        sys.exit(f"ERROR: O*NET abilities file missing columns {missing}. Columns: {list(onet.columns)}")
    im = onet[onet["Scale ID"] == "IM"]
    names = set(im["Element Name"].unique())
    not_in_onet, not_in_csa = sorted(set(feature_cols) - names), sorted(names - set(feature_cols))
    if not_in_onet or not_in_csa:
        sys.exit("ERROR: ability names do not match.\n"
                 f"  In Course-Skill Atlas but not O*NET: {not_in_onet}\n"
                 f"  In O*NET but not Course-Skill Atlas: {not_in_csa}")
    wide = im.pivot_table(index=["O*NET-SOC Code", "Title"], columns="Element Name",
                          values="Data Value", aggfunc="mean")[feature_cols].dropna().reset_index()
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
# Per-eps analysis
# --------------------------------------------------------------------------- #

def academic_flexibility(G: nx.Graph, members: dict) -> pd.DataFrame:
    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    comp_of = {n: i for i, c in enumerate(comps) for n in c}
    rows = {n: {"node_id": n, "node_size": len(members[n]), "component_size": len(comps[comp_of[n]]),
                "component_id": np.nan, "betweenness": np.nan, "bridge_percentile": np.nan, "is_bridge_node": False}
            for n in G.nodes}
    for cid, comp in enumerate(c for c in comps if len(c) >= MIN_COMPONENT_NODES):
        H = ordered_subgraph(G, comp)
        betw = pd.Series(nx.betweenness_centrality(H, normalized=True))
        pct = betw.rank(pct=True) * 100                            # within-component percentile
        eligible = [n for n in H.nodes if len(members[n]) >= BRIDGE_MIN_NODE_SIZE]
        k = max(1, int(np.ceil(BRIDGE_TOP_FRACTION * len(eligible)))) if eligible else 0
        # Select on raw betweenness (descending), exact ties broken by node id (ascending); the
        # within-component percentile is kept for the correlation analysis but not used for selection.
        chosen = set(sorted(eligible, key=lambda n: (-float(betw[n]), n))[:k])
        for n in H.nodes:
            rows[n].update(component_id=cid, betweenness=float(betw[n]), bridge_percentile=float(pct[n]), is_bridge_node=n in chosen)
    return pd.DataFrame(rows.values())


def career_flexibility(df, feature_cols, node_ids, members, occ):
    codes, titles = occ["O*NET-SOC Code"].to_numpy(), occ["Title"].to_numpy()
    n_occ = len(occ)
    occ_profiles = row_standardize(occ[feature_cols].to_numpy(dtype=float))
    raw = df[feature_cols].to_numpy(dtype=float)
    centroids = row_standardize(np.vstack([raw[members[n]].mean(axis=0) for n in node_ids]))   # positional = .iloc
    dist = cosine_distance_matrix(centroids, occ_profiles)
    k_for = {p: max(1, int(np.ceil(p / 100.0 * n_occ))) for p in PERCENTS}
    rows = []
    for i, n in enumerate(node_ids):
        order = np.argsort(dist[i]); sd = dist[i, order]
        rec = {"node_id": n,
               "top_fields_in_node": "; ".join(f"{f}:{c}" for f, c in Counter(df["field_name"].iloc[members[n]]).most_common(5))}
        for p in PERCENTS:
            rec[f"career_radius_{pct_tag(p)}"] = float(sd[k_for[p] - 1])
        rec["mean_radius_1_to_20pct"] = float(np.mean([rec[f"career_radius_{pct_tag(p)}"] for p in MEAN_RANGE]))
        rec["top_10_closest_occupations"] = "; ".join(f"{titles[j]} ({codes[j]}, {dist[i, j]:.4f})" for j in order[:TOP_OCC])
        rows.append(rec)
    out = pd.DataFrame(rows)
    for p in PERCENTS:
        out[f"career_flexibility_percentile_{pct_tag(p)}"] = (-out[f"career_radius_{pct_tag(p)}"]).rank(pct=True) * 100
    out[MAIN_CAREER] = (-out["mean_radius_1_to_20pct"]).rank(pct=True) * 100
    # Monotonicity: 1% <= 5% <= 10% <= 50% (and the full sequence) must hold for every node.
    key = out[[f"career_radius_{pct_tag(p)}" for p in (1, 5, 10, 50)]].to_numpy()
    full = out[[f"career_radius_{pct_tag(p)}" for p in PERCENTS]].to_numpy()
    bad_key = (np.diff(key, axis=1) < -1e-12).any(axis=1); bad_full = (np.diff(full, axis=1) < -1e-12).any(axis=1)
    if bad_key.any() or bad_full.any():
        print(f"  WARNING: radius monotonicity violated for {int(bad_key.sum())} node(s) on 1/5/10/50% and "
              f"{int(bad_full.sum())} node(s) on the full sequence")
    else:
        print("  Monotonicity check passed (1% <= 5% <= 10% <= 50% and full sequence) for every node")
    return out


def spearman(x: pd.Series, y: pd.Series):
    m = x.notna() & y.notna()
    r = stats.spearmanr(x[m], y[m])
    return float(r.statistic), float(r.pvalue), int(m.sum())


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(color="#e1e0d9", linewidth=0.6); ax.set_axisbelow(True)


def scatter_nodes(nodes, rho, pval, n, eps):
    tag = eps_tag(eps)
    d = nodes[nodes["bridge_percentile"].notna()]
    fig, ax = plt.subplots(figsize=(8, 6.5), dpi=150)
    for flag, colour, label in ((False, OTHER_COLOUR, "non-bridge node"), (True, BRIDGE_COLOUR, "bridge node")):
        s = d[d["is_bridge_node"] == flag]
        ax.scatter(s["bridge_percentile"], s[MAIN_CAREER], s=28, c=colour, alpha=0.75, edgecolors="white", linewidths=0.4,
                   label=f"{label} (n={len(s)})")
    _style(ax)
    ax.set_xlabel("bridge_percentile within component (higher = more bridge-like)")
    ax.set_ylabel(f"{MAIN_CAREER} (higher = more career-flexible)")
    ax.set_title(f"Mapper nodes (curriculum rows, eps = {eps:g}): academic vs career flexibility", loc="left")
    ax.text(0.98, 0.98, f"Spearman rho = {rho:.3f}\np = {pval:.3g}\nn = {n} scored nodes", transform=ax.transAxes,
            ha="right", va="top", fontsize=9, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#c3c2b7"))
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIGURES / f"bridge_vs_career_scatter_{tag}.png"); plt.close(fig)
    d = d.assign(node_type=np.where(d["is_bridge_node"], "bridge node", "non-bridge node"))
    figp = px.scatter(d, x="bridge_percentile", y=MAIN_CAREER, color="node_type",
                      color_discrete_map={"bridge node": BRIDGE_COLOUR, "non-bridge node": OTHER_COLOUR},
                      hover_data={"node_id": True, "node_size": True, "component_id": True, "huge_node_flag": True, "betweenness": ":.4f",
                                  "mean_radius_1_to_20pct": ":.4f", "top_fields_in_node": True, "bridge_percentile": ":.1f", MAIN_CAREER: ":.1f"},
                      title=f"Mapper nodes (curriculum rows, eps = {eps:g}): academic vs career flexibility")
    figp.add_annotation(x=0.98, y=0.98, xref="paper", yref="paper", xanchor="right", yanchor="top", showarrow=False,
                        text=f"Spearman rho = {rho:.3f}<br>p = {pval:.3g}<br>n = {n} scored nodes", bgcolor="white", bordercolor="#c3c2b7")
    figp.update_layout(template="plotly_white", legend_title_text="")
    figp.write_html(HTML / f"bridge_vs_career_scatter_{tag}.html", include_plotlyjs="cdn")


def boxplot_bridge(nodes, eps):
    tag = eps_tag(eps)
    d = nodes[nodes["bridge_percentile"].notna()]
    groups = [d.loc[~d["is_bridge_node"], MAIN_CAREER], d.loc[d["is_bridge_node"], MAIN_CAREER]]
    labels = [f"non-bridge nodes (n={len(groups[0])})", f"bridge nodes (n={len(groups[1])})"]
    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=150)
    bp = ax.boxplot(groups, tick_labels=labels, widths=0.5, patch_artist=True, showfliers=False, medianprops=dict(color="#0b0b0b"))
    for patch, colour in zip(bp["boxes"], (OTHER_COLOUR, BRIDGE_COLOUR)):
        patch.set(facecolor=colour, alpha=0.35, edgecolor=colour)
    rng = np.random.default_rng(0)
    for i, (g, colour) in enumerate(zip(groups, (OTHER_COLOUR, BRIDGE_COLOUR)), start=1):
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(g)), g, s=14, c=colour, alpha=0.6, linewidths=0)
    _style(ax); ax.grid(axis="x", visible=False)
    ax.set_ylabel(f"{MAIN_CAREER} (higher = more career-flexible)")
    ax.set_title(f"Career flexibility: bridge vs non-bridge Mapper nodes (eps = {eps:g})", loc="left")
    fig.tight_layout(); fig.savefig(FIGURES / f"bridge_vs_nonbridge_career_boxplot_{tag}.png"); plt.close(fig)
    figp = go.Figure()
    for g, label, colour in zip(groups, labels, (OTHER_COLOUR, BRIDGE_COLOUR)):
        figp.add_trace(go.Box(y=g, name=label, boxpoints="all", jitter=0.35, pointpos=0, marker_color=colour,
                              hovertext=d.loc[g.index, "node_id"], line_color=colour, fillcolor=colour, opacity=0.6))
    figp.update_layout(template="plotly_white", showlegend=False, title=f"Career flexibility: bridge vs non-bridge Mapper nodes (eps = {eps:g})",
                       yaxis_title=f"{MAIN_CAREER} (higher = more career-flexible)")
    figp.write_html(HTML / f"bridge_vs_nonbridge_career_boxplot_{tag}.html", include_plotlyjs="cdn")


def mapper_diagrams(mapper, graph, G, nodes, eps):
    tag = eps_tag(eps)
    t = nodes.set_index("node_id"); order = list(G.nodes)
    values = t.loc[order, MAIN_CAREER].to_numpy(dtype=float)
    counts = np.array([len(graph["nodes"][n]) for n in order], dtype=float)
    cmap = plt.get_cmap("viridis_r"); norm = matplotlib.colors.Normalize(vmin=0, vmax=100)
    root = np.sqrt(counts); span = root.max() - root.min()
    sizes = 80 + 420 * ((root - root.min()) / span if span > 0 else np.zeros_like(root))
    title = f"Course-Skill Atlas Mapper (eps={eps:g}), coloured by career flexibility percentile"
    pos = ring_layout(G)
    fig, ax = plt.subplots(figsize=(16, 14), dpi=200)
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#c3c2b7", width=0.6, alpha=0.8)
    sc = nx.draw_networkx_nodes(G, pos, ax=ax, node_size=sizes, node_color=values, cmap=cmap, edgecolors="white", linewidths=0.6, alpha=0.95)
    sc.set_norm(norm)
    cbar = fig.colorbar(sc, ax=ax, shrink=0.5, pad=0.01); cbar.set_label(MAIN_CAREER); cbar.outline.set_visible(False)
    cbar.ax.text(0.5, 1.02, "higher = more career-flexible (purple)", transform=cbar.ax.transAxes, ha="center", va="bottom", fontsize=9)
    cbar.ax.text(0.5, -0.02, "lower = less career-flexible (yellow)", transform=cbar.ax.transAxes, ha="center", va="top", fontsize=9)
    ax.set_title(f"{title}: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges (size = curricula in node)", loc="left")
    ax.set_aspect("equal"); ax.set_axis_off()
    fig.tight_layout(); fig.savefig(FIGURES / f"mapper_career_flexibility_{tag}.png", dpi=200); plt.close(fig)

    path = HTML / f"mapper_career_flexibility_{tag}.html"
    mapper.visualize(graph, path_html=str(path), title=title)
    colour = {n: matplotlib.colors.to_hex(cmap(norm(v))) for n, v in zip(order, values)}
    info = {}
    for n in order:
        r = t.loc[n]
        occs = "".join(f"<li>{html_lib.escape(o)}</li>" for o in str(r["top_10_closest_occupations"]).split("; "))
        bridge_txt = ("yes" if r["is_bridge_node"] else "no") if pd.notna(r["bridge_percentile"]) else "n/a (small component)"
        info[n] = (f"<h2>Career flexibility</h2><p><b>node_id:</b> {html_lib.escape(n)}<br><b>node_size:</b> {int(r['node_size'])}"
                   f"{' (huge node)' if r['huge_node_flag'] else ''}<br><b>bridge node:</b> {bridge_txt}</p>"
                   f"<p><b>top fields:</b> {html_lib.escape(str(r['top_fields_in_node']))}</p>"
                   f"<p><b>mean_radius_1_to_20pct:</b> {r['mean_radius_1_to_20pct']:.4f}<br>"
                   f"<b>{MAIN_CAREER}:</b> {r[MAIN_CAREER]:.1f} <span style='opacity:.7'>(higher = more career-flexible)</span></p>"
                   f"<p><b>closest occupations (title, code, distance):</b></p><ol>{occs}</ol><hr>")
    stops = ", ".join(f"{matplotlib.colors.to_hex(cmap(x))} {x*100:.0f}%" for x in np.linspace(0, 1, 6))
    css = "\n".join(f"#node-{n} .circle {{ fill: {c} !important; }}" for n, c in colour.items())
    block = f"""
<style>
{css}
#career_info {{ margin-bottom: 12px; }} #career_info ol {{ padding-left: 1.4em; margin: 4px 0; }}
#career_legend {{ position: fixed; left: 12px; bottom: 12px; background: rgba(255,255,255,0.92); color: #111;
  padding: 8px 10px; border-radius: 6px; font: 12px sans-serif; z-index: 1000; width: 240px; }}
#career_legend .bar {{ height: 12px; border-radius: 3px; margin: 6px 0 2px 0; background: linear-gradient(to right, {stops}); }}
#career_legend .ends {{ display: flex; justify-content: space-between; }}
#tooltip_content .histogram-wrapper, #meta_content .histogram {{ display: none; }}
</style>
<script>
(function () {{
  var INFO = {json.dumps(info)};
  var original_set_focus_node = set_focus_node;
  set_focus_node = function (d) {{
    original_set_focus_node(d);
    var details = d3.select('#tooltip_content_focus_node .details');
    var box = details.select('#career_info');
    if (box.empty()) {{ box = details.insert('div', ':first-child').attr('id', 'career_info'); }}
    box.html((d != null && INFO[d.name]) ? INFO[d.name] : '');
  }};
  d3.selectAll('#meta_content h3').each(function () {{
    var h = d3.select(this);
    if (h.text().trim() === 'Color function') {{ d3.select(this.nextElementSibling).text('{MAIN_CAREER} (higher = more career-flexible)'); }}
    if (h.text().trim() === 'Node Color Function') {{ d3.select(this.nextElementSibling).text('per node (see legend)'); }}
  }});
  var lg = d3.select('body').append('div').attr('id', 'career_legend');
  lg.append('div').style('font-weight', 'bold').text('{MAIN_CAREER}');
  lg.append('div').attr('class', 'bar');
  var ends = lg.append('div').attr('class', 'ends');
  ends.append('span').text('0 less flexible (yellow)');
  ends.append('span').text('100 more flexible (purple)');
}})();
</script>
"""
    page = path.read_text()
    if "</body>" not in page:
        sys.exit(f"ERROR: could not find </body> in {path}.")
    path.write_text(page.replace("</body>", block + "</body>", 1))


def analyse_eps(eps, df, feature_cols, X, occ):
    print(f"\n=== eps = {eps:g} ===")
    mapper = km.KeplerMapper(verbose=0)
    lens = mapper.fit_transform(X, projection=PCA(n_components=2, random_state=0))
    graph = mapper.map(lens, X, cover=km.Cover(n_cubes=N_CUBES, perc_overlap=PERC_OVERLAP),
                       clusterer=DBSCAN(eps=eps, min_samples=DBSCAN_MIN_SAMPLES))
    G = km.adapter.to_nx(graph)
    node_ids = list(G.nodes)
    if not node_ids:
        sys.exit(f"ERROR: Mapper produced no nodes at eps={eps}.")
    members = {n: np.asarray(graph["nodes"][n], dtype=int) for n in node_ids}
    n_comp = nx.number_connected_components(G)
    print(f"  Mapper nodes: {G.number_of_nodes()}  |  edges: {G.number_of_edges()}  |  components: {n_comp}")

    nodes = academic_flexibility(G, members).merge(career_flexibility(df, feature_cols, node_ids, members, occ), on="node_id")
    nodes["huge_node_flag"] = nodes["node_size"] > nodes["node_size"].quantile(HUGE_NODE_QUANTILE)
    radius_cols = [f"career_radius_{pct_tag(p)}" for p in PERCENTS]
    pct_cols = [f"career_flexibility_percentile_{pct_tag(p)}" for p in PERCENTS]
    nodes = nodes[["node_id", "node_size", "huge_node_flag", "component_id", "component_size", "is_bridge_node", "betweenness",
                   "bridge_percentile"] + radius_cols + pct_cols + ["mean_radius_1_to_20pct", MAIN_CAREER, "top_fields_in_node",
                   "top_10_closest_occupations"]]
    nodes = nodes.sort_values(["bridge_percentile", MAIN_CAREER], ascending=False, na_position="last")
    scored = nodes[nodes["bridge_percentile"].notna()]
    bridge = scored[scored["is_bridge_node"]]
    print(f"  Nodes in components with >= {MIN_COMPONENT_NODES} nodes: {len(scored)} of {len(nodes)}  |  bridge nodes: {len(bridge)}")
    tag = eps_tag(eps)
    nodes.to_csv(TABLES / f"academic_vs_career_nodes_{tag}.csv", index=False)

    rho, pval, n = spearman(nodes["bridge_percentile"], nodes[MAIN_CAREER])
    sp = pd.DataFrame([dict(zip(("percentage", "spearman_rho", "p_value", "n_nodes"),
                                (p, *spearman(nodes["bridge_percentile"], nodes[f"career_flexibility_percentile_{pct_tag(p)}"])))) for p in PERCENTS])
    sp.to_csv(TABLES / f"spearman_by_career_radius_percent_{tag}.csv", index=False)
    nb = scored[~scored["is_bridge_node"]]
    mwu = stats.mannwhitneyu(bridge[MAIN_CAREER], nb[MAIN_CAREER], alternative="two-sided") if len(bridge) and len(nb) else None
    k = int(np.ceil(TOP_SHARE * len(scored)))
    overlap = len(set(scored.nlargest(k, "bridge_percentile")["node_id"]) & set(scored.nlargest(k, MAIN_CAREER)["node_id"]))
    # Top bridge fields: curricula (unique rows) inside bridge nodes, counted by field.
    bridge_rows = np.unique(np.concatenate([members[n] for n in bridge["node_id"]])) if len(bridge) else np.array([], dtype=int)
    top_fields = Counter(df["field_name"].iloc[bridge_rows]).most_common(5)
    print(f"  Spearman rho = {rho:.4f}, p = {pval:.3g}, n = {n}  |  bridge median {bridge[MAIN_CAREER].median():.1f} vs "
          f"non-bridge median {nb[MAIN_CAREER].median():.1f}  |  top-10% overlap {overlap} of {k}")

    scatter_nodes(nodes, rho, pval, n, eps); boxplot_bridge(nodes, eps); mapper_diagrams(mapper, graph, G, nodes, eps)
    print(f"  Saved tables/figures/html for {tag}")
    return {"eps": eps, "n_nodes": G.number_of_nodes(), "n_edges": G.number_of_edges(), "n_components": n_comp,
            "n_nodes_scored": len(scored), "n_bridge_nodes": len(bridge), "n_huge_nodes": int(nodes["huge_node_flag"].sum()),
            "top_bridge_fields": "; ".join(f"{f}:{c}" for f, c in top_fields),
            "spearman_rho": rho, "p_value": pval, "n_for_spearman": n,
            "bridge_median_career_pct": float(bridge[MAIN_CAREER].median()) if len(bridge) else np.nan,
            "nonbridge_median_career_pct": float(nb[MAIN_CAREER].median()) if len(nb) else np.nan,
            "mannwhitney_p": float(mwu.pvalue) if mwu is not None else np.nan,
            "top10pct_overlap": overlap, "top10pct_k": k, "top10pct_expected": TOP_SHARE * k,
            "_nodes": nodes, "_sp": sp}


def write_summary(res: dict, sens: pd.DataFrame, counts: dict):
    eps = res["eps"]; nodes = res["_nodes"]; sp = res["_sp"]
    scored = nodes[nodes["bridge_percentile"].notna()]
    b, nb = scored[scored["is_bridge_node"]], scored[~scored["is_bridge_node"]]
    rhos = sens["spearman_rho"]; ps = sens["p_value"]
    same_sign = (np.sign(rhos) == np.sign(rhos.iloc[0])).all()
    all_ns = (ps >= 0.05).all(); all_sig = (ps < 0.05).all()
    if all_ns:
        stability = (f"STABLE ACROSS EPS: rho stays between {rhos.min():+.3f} and {rhos.max():+.3f} and is not significant "
                     f"(p >= 0.05) at every eps tested ({', '.join(f'{e:g}' for e in sens['eps'])}).")
    elif all_sig and same_sign:
        stability = (f"STABLE ACROSS EPS: rho keeps the same sign ({rhos.min():+.3f} to {rhos.max():+.3f}) and is significant at every eps tested.")
    else:
        stability = (f"NOT STABLE ACROSS EPS: rho ranges {rhos.min():+.3f} to {rhos.max():+.3f} with p-values "
                     f"{', '.join(f'{p:.3g}' for p in ps)}; significance and/or sign change with eps.")
    weak = len(b) < WEAK_BRIDGE_COUNT
    L = [
        f"Academic flexibility vs career flexibility: curriculum-level Mapper, eps = {eps:g}, Course-Skill Atlas x O*NET",
        "=" * 100,
        f"Curriculum rows (university + major + year) after filtering: {counts['rows']}  |  years {counts['years']}",
        f"Mapper: PCA-2 lens, n_cubes={N_CUBES}, perc_overlap={PERC_OVERLAP}, DBSCAN(eps={eps:g}, min_samples={DBSCAN_MIN_SAMPLES})",
        f"Mapper nodes: {res['n_nodes']}  |  edges: {res['n_edges']}  |  components: {res['n_components']}",
        f"Nodes scored for bridge-ness (components with >= {MIN_COMPONENT_NODES} nodes): {len(scored)} of {len(nodes)}; "
        f"all {len(nodes)} nodes are in the node table with career values",
        f"Bridge nodes: {len(b)}  |  non-bridge scored nodes: {len(nb)}  |  huge nodes (size > 95th pct): {res['n_huge_nodes']}",
        f"Top bridge fields (curricula inside bridge nodes): {res['top_bridge_fields']}",
        f"O*NET occupations: {counts['occupations']}",
        "",
        "1. Main correlation (within-component bridge_percentile vs career_flexibility_percentile_mean_1_to_20)",
        f"   Spearman rho = {res['spearman_rho']:.4f},  p = {res['p_value']:.3g},  n = {res['n_for_spearman']} nodes",
        "   Meaning: rho measures whether nodes ranking higher on bridge-likeness also rank higher on career flexibility",
        "   (+1 identical rankings, 0 no monotone relation, -1 reversed). p is the probability of a rank correlation at",
        "   least this strong if the two were unrelated. This is an association measure; it does not test causation.",
        "",
        "2. Bridge nodes vs non-bridge nodes (career_flexibility_percentile_mean_1_to_20, 0-100)",
        f"   bridge nodes:      median = {b[MAIN_CAREER].median():.1f},  mean = {b[MAIN_CAREER].mean():.1f}  (n = {len(b)})",
        f"   non-bridge nodes:  median = {nb[MAIN_CAREER].median():.1f},  mean = {nb[MAIN_CAREER].mean():.1f}  (n = {len(nb)})",
        f"   Mann-Whitney U (two-sided) p = {res['mannwhitney_p']:.3g}",
        ("   WEAK COMPARISON: only " + str(len(b)) + f" bridge nodes (< {WEAK_BRIDGE_COUNT}); group medians and the U test rest on a small "
         "sample and should not carry weight.") if weak else "   Bridge-node count is large enough for a group comparison.",
        "",
        f"3. Top {int(TOP_SHARE*100)}% overlap",
        f"   top-{int(TOP_SHARE*100)}% bridge-like scored nodes: {res['top10pct_k']};  also top-{int(TOP_SHARE*100)}% career-flexible: "
        f"{res['top10pct_overlap']};  expected if independent: {res['top10pct_expected']:.1f}",
        "",
        "4. Spearman rho by career-radius percentage (see spearman_by_career_radius_percent CSV for this eps)",
    ] + [f"   {r.percentage:>5g}%  rho = {r.spearman_rho:+.4f}  p = {r.p_value:.3g}" for r in sp.itertuples(index=False)] + [
        "",
        "5. Stability across Mapper eps values (see tables/mapper_eps_sensitivity_summary.csv)",
    ] + [f"   eps = {r.eps:g}: {r.n_nodes} nodes, {r.n_bridge_nodes} bridge nodes, rho = {r.spearman_rho:+.4f}, p = {r.p_value:.3g}"
         for r in sens.itertuples(index=False)] + [
        f"   {stability}",
        "",
        "Scope note: these numbers describe similarity between curriculum ability profiles and O*NET occupation",
        "ability-importance profiles and their association with Mapper graph position. They do not show that bridge",
        "regions cause career flexibility, nor that students obtain particular jobs.",
    ]
    (OUT / f"bridge_career_comparison_summary_{eps_tag(eps)}.txt").write_text("\n".join(L) + "\n")


def main() -> None:
    for d in (TABLES, FIGURES, HTML):
        d.mkdir(parents=True, exist_ok=True)
    df, feature_cols, X, years = load_curricula()
    occ = load_onet_occupations(feature_cols)
    results = [analyse_eps(eps, df, feature_cols, X, occ) for eps in EPS_VALUES]
    sens = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in results])
    sens.to_csv(TABLES / "mapper_eps_sensitivity_summary.csv", index=False)
    counts = {"rows": len(df), "years": f"{years[0]}-{years[1]}", "occupations": len(occ)}
    for r in results:
        write_summary(r, sens, counts)
    print("\nSaved: tables/mapper_eps_sensitivity_summary.csv and one bridge_career_comparison_summary_eps_<eps>.txt per eps")
    print(sens[["eps", "n_nodes", "n_edges", "n_components", "n_bridge_nodes", "spearman_rho", "p_value"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
