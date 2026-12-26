"""
knowledge_graph/kg_visualizer.py
──────────────────────────────────
Converts the RDF graph into an interactive PyVis HTML visualization.

Node types and colours:
  🟣 ResearchPaper   — purple  (#7B2D8B)
  🔵 Method          — blue    (#2E75B6)
  🟢 Contribution    — green   (#1A7F4B)
  🔴 Limitation      — red     (#C0392B)
  🟡 ResearchTopic   — gold    (#F5C518)

Edge types:
  hasContribution    — green
  usesMethod         — blue
  hasLimitation      — red
  sharedMethodWith   — blue dashed
  sharedLimitationWith — red dashed
  aboutTopic         — gold
"""

from rdflib import Graph, RDF
from rdflib.namespace import RDFS
from knowledge_graph.kg_builder import KG

try:
    from pyvis.network import Network
    PYVIS_AVAILABLE = True
except ImportError:
    PYVIS_AVAILABLE = False


NODE_COLORS = {
    "ResearchPaper":  {"color": "#7B2D8B", "shape": "box",     "size": 25},
    "Method":         {"color": "#2E75B6", "shape": "ellipse", "size": 18},
    "Contribution":   {"color": "#1A7F4B", "shape": "ellipse", "size": 18},
    "Limitation":     {"color": "#C0392B", "shape": "ellipse", "size": 18},
    "ResearchTopic":  {"color": "#F5C518", "shape": "star",    "size": 30},
}

EDGE_COLORS = {
    "hasContribution":     "#1A7F4B",
    "usesMethod":          "#2E75B6",
    "hasLimitation":       "#C0392B",
    "sharedMethodWith":    "#2E75B6",
    "sharedLimitationWith":"#C0392B",
    "aboutTopic":          "#F5C518",
}


def _get_label(g: Graph, uri) -> str:
    """Get the rdfs:label of a URI, or derive from URI string."""
    for _, _, label in g.triples((uri, RDFS.label, None)):
        text = str(label)
        return text[:40] + ("..." if len(text) > 40 else "")
    # fallback: use last part of URI
    return str(uri).split("/")[-1][:40]


def _get_type(g: Graph, uri) -> str:
    """Get the kg: type name of a URI."""
    for _, _, t in g.triples((uri, RDF.type, None)):
        local = str(t).replace(str(KG), "")
        if local in NODE_COLORS:
            return local
    return "Unknown"


def build_pyvis_html(g: Graph, height: str = "600px", show_shared: bool = True) -> str:
    """
    Build an interactive PyVis HTML string from the RDF graph.
    Returns raw HTML to embed in Streamlit.
    """
    if not PYVIS_AVAILABLE:
        return "<p>pyvis not installed. Run: pip install pyvis</p>"

    net = Network(
        cdn_resources="in_line",      # works without internet
        height=height,
        width="100%",
        bgcolor="#1a1a2e",
        font_color="white",
        directed=True,
    )
    net.barnes_hut(
        gravity=-8000,
        central_gravity=0.3,
        spring_length=150,
        spring_strength=0.05,
        damping=0.09,
    )

    added_nodes: set = set()

    # ── Add all typed nodes ───────────────────────────────────────────────────
    for type_name, style in NODE_COLORS.items():
        type_uri = KG[type_name]
        for subject, _, _ in g.triples((None, RDF.type, type_uri)):
            node_id = str(subject)
            if node_id in added_nodes:
                continue
            added_nodes.add(node_id)

            label = _get_label(g, subject)
            full_label = _get_label(g, subject)

            # Tooltip — show full label
            title = f"<b>{type_name}</b><br>{full_label}"

            net.add_node(
                node_id,
                label=label,
                title=title,
                color=style["color"],
                shape=style["shape"],
                size=style["size"],
                font={"color": "white", "size": 13},
                borderWidth=2,
            )

    # ── Add edges ─────────────────────────────────────────────────────────────
    edge_predicates = {
        KG.hasContribution:      ("hasContribution",      False),
        KG.usesMethod:           ("usesMethod",           False),
        KG.hasLimitation:        ("hasLimitation",        False),
        KG.sharedMethodWith:     ("sharedMethodWith",     True),
        KG.sharedLimitationWith: ("sharedLimitationWith", True),
        KG.aboutTopic:           ("aboutTopic",           False),
    }

    added_edges: set = set()

    for pred_uri, (pred_name, dashed) in edge_predicates.items():
        if dashed and not show_shared:
            continue
        color = EDGE_COLORS.get(pred_name, "#999999")
        for s, _, o in g.triples((None, pred_uri, None)):
            src = str(s)
            dst = str(o)
            if src not in added_nodes or dst not in added_nodes:
                continue
            # shared links are stored in both directions; draw them once
            edge_key = f"{pred_name}|" + "|".join(sorted((src, dst)) if dashed else (src, dst))
            if edge_key in added_edges:
                continue
            added_edges.add(edge_key)

            net.add_edge(
                src, dst,
                title=pred_name,
                color=color,
                dashes=dashed,
                width=2 if not dashed else 1,
                arrows="" if dashed else "to",
            )

    # ── Legend note ───────────────────────────────────────────────────────────
    net.set_options("""
    var options = {
        "nodes": {
            "borderWidth": 2,
            "borderWidthSelected": 4
        },
        "edges": {
            "smooth": {"type": "dynamic"}
        },
        "interaction": {
            "hover": true,
            "navigationButtons": true,
            "keyboard": {"enabled": true}
        },
        "physics": {
            "barnesHut": {
                "gravitationalConstant": -8000,
                "springLength": 150
            },
            "stabilization": {"iterations": 150}
        }
    }
    """)

    # the graph is first drawn in a hidden tab with no size, so centre it whenever its size changes
    centre = "<script>new ResizeObserver(() => network.fit()).observe(document.getElementById('mynetwork'))</script>"
    return net.generate_html().replace("</body>", centre + "</body>")


def build_networkx_graph(g: Graph):
    """
    Build a NetworkX DiGraph from the RDF graph.
    Useful for graph algorithm analysis (centrality, clustering, etc.)
    """
    try:
        import networkx as nx
    except ImportError:
        return None

    G = nx.DiGraph()

    for type_name in NODE_COLORS:
        type_uri = KG[type_name]
        for subject, _, _ in g.triples((None, RDF.type, type_uri)):
            label = _get_label(g, subject)
            G.add_node(str(subject), label=label, node_type=type_name)

    edge_predicates = [
        KG.hasContribution, KG.usesMethod, KG.hasLimitation,
        KG.sharedMethodWith, KG.sharedLimitationWith, KG.aboutTopic,
    ]
    for pred in edge_predicates:
        pred_name = str(pred).replace(str(KG), "")
        for s, _, o in g.triples((None, pred, None)):
            if G.has_node(str(s)) and G.has_node(str(o)):
                G.add_edge(str(s), str(o), relation=pred_name)

    return G


def get_centrality_analysis(g: Graph) -> list[dict]:
    """
    Compute PageRank centrality — which nodes are most important in the graph.
    High centrality = connected to many things = important concept.
    """
    try:
        import networkx as nx
    except ImportError:
        return []

    G = build_networkx_graph(g)
    if G is None or len(G.nodes) == 0:
        return []

    # Use undirected for PageRank
    UG = G.to_undirected()
    pagerank = nx.pagerank(UG, alpha=0.85)

    results = []
    for node_id, score in sorted(pagerank.items(), key=lambda x: -x[1])[:15]:
        label = G.nodes[node_id].get("label", node_id.split("/")[-1])
        node_type = G.nodes[node_id].get("node_type", "Unknown")
        results.append({
            "concept": label,
            "type": node_type,
            "importance": round(score * 100, 3),
        })
    return results
