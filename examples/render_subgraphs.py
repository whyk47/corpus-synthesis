"""Draw retrieved subgraphs from the invented "Northwind Chill" graph.

Needs matplotlib (``pip install -e ".[viz]"``). Uses a temporary database, no
network and no private data. Writes PNG files to docs/images/.

    python examples/render_subgraphs.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx

from corpus_synthesis.exploration_engine import QuerySubgraphExplorer
from corpus_synthesis.graph_db import PropertyGraphEngine

POS = {
    "northwind": (0, 0), "depot": (1.6, 1.0), "shops": (-1.6, 1.0),
    "throughput": (3.2, 1.8), "spoilage": (3.2, 0.2), "rivals": (-3.2, 1.0),
    "price": (-3.2, -1.0), "margin": (1.6, -1.0), "waste": (3.2, -1.2),
    "sensors": (4.8, 0.8), "unrelated": (-1.0, -1.8),
}
OUT = Path(__file__).resolve().parent.parent / "docs" / "images"

NODES = [
    ("northwind", "Northwind Chill", "Company"),
    ("depot", "Automated Depot", "Technology"),
    ("throughput", "Depot Throughput", "Metric"),
    ("spoilage", "Spoilage Risk", "Bottleneck"),
    ("shops", "Corner Shops", "CustomerSegment"),
    ("sensors", "Cold-chain Sensors", "Technology"),
    ("waste", "Food Waste Cost", "Metric"),
    ("margin", "Operating Margin", "Metric"),
    ("rivals", "Regional Rivals", "EcosystemPartner"),
    ("price", "Price War", "StrategicConcept"),
    ("unrelated", "Unrelated Topic", "StrategicConcept"),
]
EDGES = [
    ("northwind", "depot", "targets"),
    ("depot", "throughput", "accelerates"),
    ("depot", "spoilage", "mitigates"),
    ("northwind", "shops", "serves"),
    ("sensors", "spoilage", "mitigates"),
    ("spoilage", "waste", "produces"),
    ("waste", "margin", "bottlenecks"),
    ("throughput", "margin", "accelerates"),
    ("rivals", "shops", "serves"),
    ("rivals", "price", "produces"),
    ("price", "margin", "bottlenecks"),
]
COLOURS = {
    "Company": "#1f5fbf",
    "Technology": "#2a9d8f",
    "Metric": "#e9a23b",
    "Bottleneck": "#d1495b",
    "CustomerSegment": "#7b5ea7",
    "EcosystemPartner": "#8d6e63",
    "StrategicConcept": "#8a8f98",
}


def draw(ax, graph, pos, names, types, in_sub, seeds, sizes=None, title=""):
    for u, v in graph.edges:
        live = u in in_sub and v in in_sub
        ax.annotate(
            "",
            xy=pos[v],
            xytext=pos[u],
            arrowprops=dict(
                arrowstyle="-|>",
                color="#444" if live else "#d5d8dc",
                lw=1.6 if live else 1.0,
                shrinkA=22,
                shrinkB=22,
            ),
        )
        mx, my = (pos[u][0] + pos[v][0]) / 2, (pos[u][1] + pos[v][1]) / 2
        ax.text(
            mx, my, graph.edges[u, v]["relationship_type"], fontsize=7.5,
            ha="center", va="center", color="#333" if live else "#c3c7cc",
            bbox=dict(fc="white", ec="none", pad=0.6),
        )
    for n in graph.nodes:
        live = n in in_sub
        size = (sizes or {}).get(n, 1700 if live else 1100)
        ax.scatter(
            *pos[n], s=size, c=COLOURS[types[n]] if live else "#eceff1",
            edgecolors="black" if n in seeds else ("#555" if live else "#d5d8dc"),
            linewidths=3 if n in seeds else 1, zorder=3,
        )
        ax.text(
            pos[n][0], pos[n][1] - 0.38, names[n], ha="center", va="top", fontsize=8.5,
            color="black" if live else "#aab0b6", zorder=4,
        )
    ax.set_title(title, fontsize=12, loc="left")
    ax.set_axis_off()
    ax.margins(0.12)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        engine = PropertyGraphEngine(Path(tmp) / "viz.db")
        try:
            for node_id, name, entity_type in NODES:
                engine.add_node(node_id, name, entity_type)
            for s, t, rel in EDGES:
                engine.add_edge(f"{s}__{t}", s, t, rel)
            explorer = QuerySubgraphExplorer(engine)
            graph = engine.to_networkx()
            names = {n: graph.nodes[n]["canonical_name"] for n in graph}
            types = {n: graph.nodes[n]["entity_type"] for n in graph}
            for u, v, d in graph.edges(data=True):
                d.setdefault("relationship_type", d.get("relationship_type", ""))
            pos = POS

            fig, axes = plt.subplots(1, 2, figsize=(16, 6.4))
            for ax, hops in zip(axes, (1, 2)):
                sub = explorer.extract_query_subgraph(["Northwind Chill"], max_hops=hops)
                ids = {n["node_id"] for n in sub["nodes"]}
                draw(
                    ax, graph, pos, names, types, ids, set(sub["seeds"]),
                    title=f"Seed: Northwind Chill, {hops} hop{'s' if hops > 1 else ''} "
                    f"({sub['node_count']} nodes, {sub['edge_count']} edges)",
                )
            fig.suptitle("Query subgraph retrieval (fictional data). Greyed nodes fall outside the subgraph.",
                         fontsize=11, x=0.01, ha="left")
            fig.tight_layout()
            fig.savefig(OUT / "subgraph-hops.png", dpi=130)
            plt.close(fig)

            sub = explorer.extract_query_subgraph(["Northwind Chill"], max_hops=2)
            ids = {n["node_id"] for n in sub["nodes"]}
            scores = explorer.compute_personalized_pagerank(["Northwind Chill"])
            top = max(scores.values())
            sizes = {n: 500 + 2600 * scores.get(n, 0) / top for n in graph}
            fig, ax = plt.subplots(figsize=(10, 6.6))
            draw(
                ax, graph, pos, names, types, ids, set(sub["seeds"]), sizes=sizes,
                title="Personalized PageRank from Northwind Chill (node size = score)",
            )
            for n, s in scores.items():
                ax.text(pos[n][0], pos[n][1], f"{s:.2f}", ha="center", va="center",
                        fontsize=8, color="white" if n in ids else "#555", fontweight="bold", zorder=5)
            handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=t, markersize=9)
                       for t, c in COLOURS.items()]
            ax.legend(handles=handles, loc="upper left", fontsize=8, frameon=False, ncol=2)
            fig.tight_layout()
            fig.savefig(OUT / "subgraph-pagerank.png", dpi=130)
            plt.close(fig)
        finally:
            engine.close()
    print("wrote", OUT)


if __name__ == "__main__":
    main()
