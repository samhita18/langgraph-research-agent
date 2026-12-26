import re

from graph.state import ResearchState
from tools.arxiv_tool import search_arxiv
from tools.semantic_scholar import search_semantic_scholar


def _key(title: str) -> str:
    return re.sub(r"[^a-z0-9]", "", title.lower())


def paper_fetch_node(state: ResearchState) -> dict:
    """Search every query and add the papers that earlier rounds did not find."""
    per_query = min(5, max(2, state["max_papers"] // 2))
    papers, warnings = list(state["raw_papers"]), list(state["warnings"])
    seen = {_key(p["title"]) for p in papers}
    sources = [("arXiv", search_arxiv)]
    if state["include_semantic_scholar"]:
        sources.append(("Semantic Scholar", search_semantic_scholar))
    for query in state["sub_queries"]:
        for name, search in sources:
            try:
                found = search(query, max_results=per_query)
            except Exception as e:                       # one failed search must not stop the others
                warnings.append(f"{name} search failed for '{query}' ({type(e).__name__}).")
                continue
            for p in found:
                if _key(p["title"]) not in seen:
                    seen.add(_key(p["title"]))
                    papers.append(p)
    return {"raw_papers": papers, "warnings": warnings}
