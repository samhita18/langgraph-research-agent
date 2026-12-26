import requests
from typing import List
from graph.state import Paper


_BASE = "https://api.semanticscholar.org/graph/v1"
_FIELDS = "paperId,title,authors,abstract,year,externalIds"


def search_semantic_scholar(query: str, max_results: int = 5) -> List[Paper]:
    """Search Semantic Scholar. Papers without an abstract are skipped, because there is nothing to analyse."""
    resp = requests.get(
        f"{_BASE}/paper/search",
        params={"query": query, "limit": max_results, "fields": _FIELDS},
        timeout=15,
    )
    resp.raise_for_status()
    data = resp.json().get("data") or []

    papers: List[Paper] = []
    for item in data:
        abstract = item.get("abstract") or ""
        if not abstract:
            continue 

        arxiv_id = (item.get("externalIds") or {}).get("ArXiv", "")
        url = (
            f"https://arxiv.org/abs/{arxiv_id}"
            if arxiv_id
            else f"https://www.semanticscholar.org/paper/{item['paperId']}"
        )
        papers.append(
            Paper(
                paper_id=item["paperId"],
                title=(item.get("title") or "Untitled").strip(),
                authors=[a["name"] for a in (item.get("authors") or [])[:5]],
                abstract=abstract.replace("\n", " "),
                url=url,
                published=str(item.get("year") or "no year"),
                source="semantic_scholar",
                relevance_score=None,
            )
        )
    return papers