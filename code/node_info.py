#!/usr/bin/env python3
"""Add rich hover/click node information to every existing KeplerMapper HTML page.

Usage:
    python code/node_info.py

The panel is added to each page in place: one appended <style>/<script> block prepends it
to KeplerMapper's node tooltip (shown on hover, pinned on click). Graph, colours, bridge
outlines and shaded simplices are untouched, and a page that already carries a panel is
left alone, so the script is safe to rerun.

Per node the panel shows: node_id, node_size, top 10 fields, top 10 institutions, year
range, top 10 abilities above the dataset average, and example curricula.
Bridge pages add: bridge flag, betweenness (within its component), component_id.
O*NET pages add: career radii (5%, 10%, mean 1-20%), SOC-group radii and the closest occupations.
"""

import html
import sys
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import kmapper as km

ROOT = Path(__file__).resolve().parents[1]
from career_radius import load_filtered_data, N_CUBES, PERC_OVERLAP, DBSCAN_MIN_SAMPLES
from mapper import ordered_subgraph

MAPPER_HTML = ROOT / "results" / "mapper" / "html"
BRIDGE_HTML = ROOT / "results" / "bridge" / "html"
ONET_HTML = ROOT / "results" / "career" / "html"
BRIDGE_CSV = ROOT / "results" / "bridge" / "tables" / "bridge_nodes_eps_1.2.csv"
ONET_CSV = ROOT / "results" / "career" / "tables" / "onet_radius_curve_eps_1.2.csv"

EPS_VALUES = [1.2]
BRIDGE_ONET_EPS = 1.2
MIN_COMPONENT_NODES = 5          # same threshold as the bridge script
TOP_N = 10
N_EXAMPLES = 10
EXAMPLE_COLS = ["institution_name", "field_name", "year", "syllabi_cnt"]


# --------------------------------------------------------------------------- #
# Node information
# --------------------------------------------------------------------------- #

def esc(x) -> str:
    return html.escape(str(x))


def counts_list(values, n=TOP_N) -> str:
    items = Counter(values).most_common(n)
    return "<ol>" + "".join(f"<li>{esc(k)} <span class='ni-count'>({c})</span></li>" for k, c in items) + "</ol>"


def node_info_html(node_id: str, members: np.ndarray, df: pd.DataFrame, raw: np.ndarray,
                   feature_cols: list, dataset_mean: np.ndarray, extra: str = "") -> str:
    rows = df.iloc[members]
    years = rows["year"]
    diff = raw[members].mean(axis=0) - dataset_mean
    top_ab = np.argsort(-diff)[:TOP_N]
    abilities = "<ol>" + "".join(
        f"<li>{esc(feature_cols[i])} <span class='ni-count'>(+{diff[i]:.3f})</span></li>"
        for i in top_ab if diff[i] > 0) + "</ol>"
    cols = [c for c in EXAMPLE_COLS if c in rows.columns]
    ex_rows = "".join("<tr>" + "".join(f"<td>{esc(r[c])}</td>" for c in cols) + "</tr>"
                      for _, r in rows.head(N_EXAMPLES).iterrows())
    examples = (f"<table class='ni-table'><thead><tr>{''.join(f'<th>{esc(c)}</th>' for c in cols)}</tr></thead>"
                f"<tbody>{ex_rows}</tbody></table>")
    return (
        f"<h2>Node information</h2>"
        f"<p><b>node_id:</b> {esc(node_id)}<br><b>node_size:</b> {len(members)} curricula<br>"
        f"<b>year range:</b> {int(years.min())}-{int(years.max())}</p>"
        f"{extra}"
        f"<h3>Top {TOP_N} fields / majors</h3>{counts_list(rows['field_name'])}"
        f"<h3>Top {TOP_N} institutions</h3>{counts_list(rows['institution_name'])}"
        f"<h3>Top {TOP_N} abilities above dataset average</h3>{abilities}"
        f"<h3>Example curricula ({min(N_EXAMPLES, len(rows))} of {len(rows)})</h3>{examples}<hr>"
    )


def bridge_extras(G: nx.Graph) -> dict:
    """Per node: bridge flag from the bridge table, plus betweenness and component id
    computed exactly as the bridge script does (per component, components of >= 5 nodes)."""
    bridge = pd.read_csv(BRIDGE_CSV).set_index("node_id") if BRIDGE_CSV.exists() else pd.DataFrame()
    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    considered = [c for c in comps if len(c) >= MIN_COMPONENT_NODES]
    betw, comp_id = {}, {}
    for cid, comp in enumerate(considered):
        for n, b in nx.betweenness_centrality(ordered_subgraph(G, comp), normalized=True).items():
            betw[n], comp_id[n] = b, cid
    if len(bridge):
        # Sanity check: recomputed betweenness must agree with the saved table.
        diffs = [abs(betw.get(n, np.nan) - row["betweenness"]) for n, row in bridge.iterrows()]
        print(f"  bridge betweenness check: max |recomputed - table| = {np.nanmax(diffs):.2e}")
    out = {}
    for n in G.nodes:
        is_bridge = n in bridge.index
        comp_txt = str(comp_id[n]) if n in comp_id else f"n/a (component has < {MIN_COMPONENT_NODES} nodes)"
        betw_txt = f"{betw[n]:.4f}" if n in betw else "n/a"
        out[n] = (f"<p class='ni-bridge'><b>bridge node:</b> {'yes' if is_bridge else 'no'}<br>"
                  f"<b>betweenness centrality:</b> {betw_txt}<br><b>component_id:</b> {comp_txt}</p>")
    return out


def onet_extras() -> dict:
    if not ONET_CSV.exists():
        print(f"  WARNING: {ONET_CSV.relative_to(ROOT)} not found; O*NET pages get no O*NET section")
        return {}
    t = pd.read_csv(ONET_CSV)
    out = {}
    for r in t.itertuples(index=False):
        occs = "".join(f"<li>{esc(o)}</li>" for o in str(r.top_10_closest_occupations).split("; "))
        out[r.node_id] = (
            f"<p><b>career_radius_5pct:</b> {r.career_radius_5pct:.4f}<br>"
            f"<b>career_radius_10pct:</b> {r.career_radius_10pct:.4f}<br>"
            f"<b>mean_radius_1_to_20pct:</b> {r.mean_radius_1_to_20pct:.4f} "
            f"<span class='ni-count'>(lower = more career-flexible)</span><br>"
            f"<b>radius to 3 / 5 / 10 SOC groups:</b> {r.radius_to_3_SOC_groups:.4f} / "
            f"{r.radius_to_5_SOC_groups:.4f} / {r.radius_to_10_SOC_groups:.4f}</p>"
            f"<h3>Closest O*NET occupations (title, code, distance)</h3><ol>{occs}</ol>")
    return out


# --------------------------------------------------------------------------- #
# HTML injection
# --------------------------------------------------------------------------- #

INJECT_TEMPLATE = """
<style>
#node_info_panel {{ margin-bottom: 12px; }}
#node_info_panel h2 {{ margin-top: 0; }}
#node_info_panel h3 {{ margin: 10px 0 2px 0; }}
#node_info_panel ol {{ padding-left: 1.4em; margin: 2px 0; }}
#node_info_panel .ni-count {{ opacity: 0.7; }}
#node_info_panel .ni-table {{ border-collapse: collapse; font-size: 0.9em; margin: 4px 0; }}
#node_info_panel .ni-table th, #node_info_panel .ni-table td {{ padding: 2px 6px; text-align: left;
  border-bottom: 1px solid rgba(128,128,128,0.35); }}
#onet_radius_info {{ display: none; }}   /* superseded by the node-info panel */
</style>
<script>
// Node information panel: prepended to KeplerMapper's tooltip on hover; click a node to pin it.
(function () {{
  var NODE_INFO = {payload};
  var previous_set_focus_node = set_focus_node;
  set_focus_node = function (d) {{
    previous_set_focus_node(d);
    var details = d3.select('#tooltip_content_focus_node .details');
    var box = details.select('#node_info_panel');
    if (box.empty()) {{ box = details.insert('div', ':first-child').attr('id', 'node_info_panel'); }}
    box.html((d != null && NODE_INFO[d.name]) ? NODE_INFO[d.name] : '');
  }};
  d3.select('#tooltip_content_no_focus_node').text('Hover over a node to see what it represents; click a node to pin its details.');
}})();
</script>
"""


MARKER = "<!-- node-info panel -->"


def inject(src: Path, node_html: dict) -> Path:
    import json
    page = src.read_text()
    if "</body>" not in page or "function set_focus_node(" not in page:
        sys.exit(f"ERROR: {src} is not a KeplerMapper page this script understands.")
    if MARKER in page:                       # already annotated; rerunning must not stack panels
        return src
    block = MARKER + INJECT_TEMPLATE.format(payload=json.dumps(node_html))
    src.write_text(page.replace("</body>", block + "</body>", 1))
    return src


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main() -> None:
    df, feature_cols = load_filtered_data()
    raw = df[feature_cols].to_numpy(dtype=float)
    dataset_mean = raw.mean(axis=0)
    X = StandardScaler().fit_transform(raw)
    mapper = km.KeplerMapper(verbose=0)
    lens = mapper.fit_transform(X, projection=PCA(n_components=2, random_state=0))

    written = []
    for eps in EPS_VALUES:
        targets = [p for p in (MAPPER_HTML / f"mapper_eps_{eps}.html", MAPPER_HTML / f"mapper_eps_{eps}_simplices.html")
                   if p.exists()]
        if eps == BRIDGE_ONET_EPS:
            targets += [p for p in (BRIDGE_HTML / "bridge_nodes_eps_1.2.html",
                                    BRIDGE_HTML / "bridge_nodes_eps_1.2_simplices.html") if p.exists()]
            targets += sorted(ONET_HTML.glob("mapper_onet_radius_*eps_1.2.html"))
        if not targets:
            continue

        graph = mapper.map(lens, X, cover=km.Cover(n_cubes=N_CUBES, perc_overlap=PERC_OVERLAP),
                           clusterer=DBSCAN(eps=eps, min_samples=DBSCAN_MIN_SAMPLES))
        G = km.adapter.to_nx(graph)
        members = {n: np.asarray(graph["nodes"][n], dtype=int) for n in G.nodes}
        print(f"eps = {eps}: {G.number_of_nodes()} nodes, {len(targets)} page(s)")

        base = {n: node_info_html(n, members[n], df, raw, feature_cols, dataset_mean) for n in G.nodes}
        bridge = bridge_extras(G) if eps == BRIDGE_ONET_EPS else {}
        onet = onet_extras() if eps == BRIDGE_ONET_EPS else {}

        for src in targets:
            if src.parent == BRIDGE_HTML:
                extra = bridge
            elif src.parent == ONET_HTML:
                extra = onet
            else:
                extra = {}
            payload = {n: node_info_html(n, members[n], df, raw, feature_cols, dataset_mean, extra.get(n, ""))
                       if extra else base[n] for n in G.nodes}
            dst = inject(src, payload)
            written.append(dst)
            print(f"  Saved: {dst.relative_to(ROOT)}")

    print(f"\n{len(written)} pages annotated.")


if __name__ == "__main__":
    main()
