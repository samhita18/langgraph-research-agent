import arxiv
from typing import List
from graph.state import Paper


def search_arxiv(query: str, max_results: int = 5) -> List[Paper]:
    client = arxiv.Client(
        page_size=5,
        delay_seconds=3,      # arXiv asks for 3 seconds between requests
        num_retries=2
    )
    search = arxiv.Search(
        query=query,
        max_results=min(max_results, 5),  # never request more than 5 at once
        sort_by=arxiv.SortCriterion.Relevance,
    )

    # errors are not hidden here: the fetch node records them as warnings in the report
    return [
        Paper(
            paper_id=r.entry_id,
            title=r.title.strip(),
            authors=[str(x) for x in r.authors[:5]],
            abstract=r.summary.strip().replace("\n", " "),
            url=r.entry_id,
            published=str(r.published.date()),
            source="arxiv",
            relevance_score=None,
        )
        for r in client.results(search)
    ]
