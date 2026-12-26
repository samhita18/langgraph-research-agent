"""
knowledge_graph/kg_queries.py
──────────────────────────────
SPARQL queries over the research knowledge graph.

They follow links across papers, so the answers come from the graph and not from the language model.
"""

from rdflib import Graph, RDF
from rdflib.namespace import RDFS
from knowledge_graph.kg_builder import KG


# ── Query 1: All papers and their titles ─────────────────────────────────────
QUERY_ALL_PAPERS = """
PREFIX kg: <http://research-agent.io/kg/>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

SELECT ?paper ?title
WHERE {
    ?paper rdf:type kg:ResearchPaper .
    ?paper rdfs:label ?title .
}
ORDER BY ?title
"""

# ── Query 2: All methods used across papers ───────────────────────────────────
QUERY_ALL_METHODS = """
PREFIX kg: <http://research-agent.io/kg/>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

SELECT ?paper_title ?method_label
WHERE {
    ?paper rdf:type kg:ResearchPaper .
    ?paper rdfs:label ?paper_title .
    ?paper kg:usesMethod ?method .
    ?method rdfs:label ?method_label .
}
ORDER BY ?paper_title
"""

# ── Query 3: Papers that share methods (cross-paper connection) ───────────────
QUERY_SHARED_METHODS = """
PREFIX kg: <http://research-agent.io/kg/>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

SELECT ?paper_a_title ?method_label ?paper_b_title
WHERE {
    ?paper_a kg:usesMethod ?method .
    ?paper_b kg:usesMethod ?method .
    FILTER (?paper_a != ?paper_b)
    FILTER (STR(?paper_a) < STR(?paper_b))
    ?paper_a rdfs:label ?paper_a_title .
    ?paper_b rdfs:label ?paper_b_title .
    ?method  rdfs:label ?method_label .
}
ORDER BY ?method_label
"""

# ── Query 4: Papers that share limitations 
QUERY_SHARED_LIMITATIONS = """
PREFIX kg: <http://research-agent.io/kg/>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

SELECT ?paper_a_title ?limit_label ?paper_b_title
WHERE {
    ?paper_a kg:hasLimitation ?limit .
    ?paper_b kg:hasLimitation ?limit .
    FILTER (?paper_a != ?paper_b)
    FILTER (STR(?paper_a) < STR(?paper_b))
    ?paper_a rdfs:label ?paper_a_title .
    ?paper_b rdfs:label ?paper_b_title .
    ?limit   rdfs:label ?limit_label .
}
ORDER BY ?limit_label
"""

# ── Query 5: All contributions
QUERY_ALL_CONTRIBUTIONS = """
PREFIX kg: <http://research-agent.io/kg/>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

SELECT ?paper_title ?contrib_label
WHERE {
    ?paper rdf:type kg:ResearchPaper .
    ?paper rdfs:label ?paper_title .
    ?paper kg:hasContribution ?contrib .
    ?contrib rdfs:label ?contrib_label .
}
ORDER BY ?paper_title
"""

# ── Query 6: Most connected papers (by shared methods + limitations) 
QUERY_MOST_CONNECTED = """
PREFIX kg: <http://research-agent.io/kg/>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

SELECT ?title (COUNT(?connected) AS ?connections)
WHERE {
    ?paper rdfs:label ?title .
    { ?paper kg:sharedMethodWith ?connected }
    UNION
    { ?paper kg:sharedLimitationWith ?connected }
}
GROUP BY ?paper ?title
ORDER BY DESC(?connections)
"""

# ── Query 7: Limitations by how many papers have them
QUERY_LIMITATIONS_BY_PAPERS = """
PREFIX kg: <http://research-agent.io/kg/>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

SELECT DISTINCT ?limit_label (COUNT(?paper) AS ?paper_count)
WHERE {
    ?paper kg:hasLimitation ?limit .
    ?limit rdfs:label ?limit_label .
}
GROUP BY ?limit ?limit_label
ORDER BY DESC(?paper_count)
"""


def run_query(g: Graph, sparql: str) -> list[dict]:
    """Run a SPARQL SELECT query. Returns one dict per row, or [{"error": ...}] for a query that is wrong."""
    try:
        result = g.query(sparql)
        return [{str(v): "" if x is None else str(x) for v, x in zip(result.vars, row)} for row in result]
    except Exception as e:
        return [{"error": str(e)}]


def get_all_papers(g: Graph) -> list[dict]:
    return run_query(g, QUERY_ALL_PAPERS)

def get_all_methods(g: Graph) -> list[dict]:
    return run_query(g, QUERY_ALL_METHODS)

def get_shared_methods(g: Graph) -> list[dict]:
    return run_query(g, QUERY_SHARED_METHODS)

def get_shared_limitations(g: Graph) -> list[dict]:
    return run_query(g, QUERY_SHARED_LIMITATIONS)

def get_all_contributions(g: Graph) -> list[dict]:
    return run_query(g, QUERY_ALL_CONTRIBUTIONS)

def get_most_connected(g: Graph) -> list[dict]:
    return run_query(g, QUERY_MOST_CONNECTED)

def get_limitations_by_papers(g: Graph) -> list[dict]:
    return run_query(g, QUERY_LIMITATIONS_BY_PAPERS)
