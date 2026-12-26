"""
knowledge_graph/kg_builder.py
──────────────────────────────
Converts paper analyses from the LangGraph research agent into a
proper RDF knowledge graph using rdflib.

Every piece of extracted knowledge becomes a triple:
  Subject  –  Predicate  –  Object

Examples:
  (paper:AttentionIsAllYouNeed) – rdf:type        – kg:ResearchPaper
  (paper:AttentionIsAllYouNeed) – kg:hasContrib   – (contrib:ProposesTransformer)
  (paper:AttentionIsAllYouNeed) – kg:usesMethod   – (method:SelfAttention)
  (paper:AttentionIsAllYouNeed) – kg:hasLimitation– (limit:HighMemoryCost)
  (paper:BERT) – kg:sharedMethodWith – (paper:AttentionIsAllYouNeed)
"""

from rdflib import Graph, Literal, RDF, URIRef, Namespace
from rdflib.namespace import RDFS, XSD
import re


# ── Namespace ──────────────────────────────────────────────────────────────────
KG = Namespace("http://research-agent.io/kg/")
SCHEMA = Namespace("http://schema.org/")


def _slug(text: str) -> str:
    """Convert text to a URI-safe slug."""
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text[:60].strip("_")


def _paper_uri(paper_id: str) -> URIRef:
    return KG[f"paper/{_slug(paper_id)}"]


def _concept_uri(concept_type: str, text: str) -> URIRef:
    """The same idea written slightly differently should be one node, or papers never share anything:
    "Graph Neural Networks (GNNs)" and "graph neural network" both become graph_neural_network."""
    text = re.sub(r"\([^)]*\)", "", text)
    words = [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "is", "us")) else w for w in _slug(text).split("_")]
    return KG[f"{concept_type}/{'_'.join(words)}"]


def build_knowledge_graph(paper_analyses: list, topic: str) -> Graph:
    """
    Build an RDF knowledge graph from paper analyses.

    Parameters
    ----------
    paper_analyses : list of PaperAnalysis dicts
    topic          : the original research topic

    Returns
    -------
    rdflib.Graph
    """
    g = Graph()
    g.bind("kg", KG)
    g.bind("schema", SCHEMA)
    g.bind("rdfs", RDFS)

    # ── Topic node ─────────────────────────────────────────────────────────────
    topic_uri = KG[f"topic/{_slug(topic)}"]
    g.add((topic_uri, RDF.type, KG.ResearchTopic))
    g.add((topic_uri, RDFS.label, Literal(topic, datatype=XSD.string)))

    for analysis in paper_analyses:
        paper_id  = analysis.get("paper_id", analysis.get("title", "unknown"))
        title     = analysis.get("title", "Untitled")
        contribs  = analysis.get("contributions", [])
        methods   = analysis.get("methods", [])
        limits    = analysis.get("limitations", [])
        summary   = analysis.get("summary", "")

        p_uri = _paper_uri(paper_id)

        # ── Paper node ─────────────────────────────────────────────────────────
        g.add((p_uri, RDF.type,         KG.ResearchPaper))
        g.add((p_uri, RDFS.label,       Literal(title[:100], datatype=XSD.string)))
        g.add((p_uri, KG.paperTitle,    Literal(title, datatype=XSD.string)))
        g.add((p_uri, KG.hasSummary,    Literal(summary[:500], datatype=XSD.string)))
        g.add((p_uri, KG.aboutTopic,    topic_uri))

        # ── Contribution nodes ────────────────────────────────────────────────
        for contrib in contribs:
            if not contrib:
                continue
            c_uri = _concept_uri("contribution", contrib)
            g.add((c_uri, RDF.type,       KG.Contribution))
            if (c_uri, RDFS.label, None) not in g:      # first spelling wins
                g.add((c_uri, RDFS.label, Literal(contrib[:120], datatype=XSD.string)))
            g.add((p_uri, KG.hasContribution, c_uri))

        # ── Method nodes ──────────────────────────────────────────────────────
        for method in methods:
            if not method:
                continue
            m_uri = _concept_uri("method", method)
            g.add((m_uri, RDF.type,       KG.Method))
            if (m_uri, RDFS.label, None) not in g:      # first spelling wins
                g.add((m_uri, RDFS.label, Literal(method[:120], datatype=XSD.string)))
            g.add((p_uri, KG.usesMethod,  m_uri))

        # ── Limitation nodes ──────────────────────────────────────────────────
        for limit in limits:
            if not limit:
                continue
            l_uri = _concept_uri("limitation", limit)
            g.add((l_uri, RDF.type,        KG.Limitation))
            if (l_uri, RDFS.label, None) not in g:      # first spelling wins
                g.add((l_uri, RDFS.label, Literal(limit[:120], datatype=XSD.string)))
            g.add((p_uri, KG.hasLimitation, l_uri))

    # ── Cross-paper edges: shared methods ─────────────────────────────────────
    # If two papers use the same method node URI (same slug), they share a method
    # We mark this explicitly with kg:sharedMethodWith
    method_to_papers: dict[str, list] = {}
    for s, p, o in g.triples((None, KG.usesMethod, None)):
        m_key = str(o)
        method_to_papers.setdefault(m_key, []).append(s)

    for m_key, papers in method_to_papers.items():
        if len(papers) > 1:
            for i, pa in enumerate(papers):
                for pb in papers[i+1:]:
                    g.add((pa, KG.sharedMethodWith, pb))
                    g.add((pb, KG.sharedMethodWith, pa))

    # ── Cross-paper edges: shared limitations ────────────────────────────────
    limit_to_papers: dict[str, list] = {}
    for s, p, o in g.triples((None, KG.hasLimitation, None)):
        l_key = str(o)
        limit_to_papers.setdefault(l_key, []).append(s)

    for l_key, papers in limit_to_papers.items():
        if len(papers) > 1:
            for i, pa in enumerate(papers):
                for pb in papers[i+1:]:
                    g.add((pa, KG.sharedLimitationWith, pb))
                    g.add((pb, KG.sharedLimitationWith, pa))

    return g


def get_graph_stats(g: Graph) -> dict:
    """Return summary statistics about the knowledge graph."""
    papers      = list(g.subjects(RDF.type, KG.ResearchPaper))
    contribs    = list(g.subjects(RDF.type, KG.Contribution))
    methods     = list(g.subjects(RDF.type, KG.Method))
    limitations = list(g.subjects(RDF.type, KG.Limitation))
    total_triples = len(g)

    # every link is stored in both directions
    links = lambda predicate: len(list(g.triples((None, predicate, None)))) // 2  # noqa: E731

    return {
        "total_triples": total_triples,
        "papers": len(papers),
        "contributions": len(contribs),
        "methods": len(methods),
        "limitations": len(limitations),
        "shared_methods": links(KG.sharedMethodWith),
        "shared_limitations": links(KG.sharedLimitationWith),
    }
