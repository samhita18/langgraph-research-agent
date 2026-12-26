from typing import List, Optional, TypedDict


class Paper(TypedDict):
    paper_id: str
    title: str
    authors: List[str]
    abstract: str
    url: str
    published: str
    source: str                         # "arxiv" | "semantic_scholar"
    relevance_score: Optional[float]    # 1-10 from the relevance filter; None = could not be scored


class PaperAnalysis(TypedDict):
    paper_id: str
    title: str
    contributions: List[str]
    methods: List[str]
    limitations: List[str]
    summary: str


class ResearchState(TypedDict):
    """Shared by every node. LangGraph saves it after each step, so everything in it must be serialisable."""
    # inputs
    topic: str
    max_papers: int
    llm_provider: str
    include_semantic_scholar: bool
    # search
    sub_queries: List[str]
    tried_queries: List[str]            # every query so far, so that a retry searches for something new
    raw_papers: List[Paper]             # unique papers from all rounds
    filtered_papers: List[Paper]
    search_rounds: int
    # human review
    removed_paper_ids: List[str]
    human_focus_note: str
    # analysis
    paper_analyses: List[PaperAnalysis]
    gap_analysis: str
    critique: str
    final_report: str
    warnings: List[str]                 # anything that went wrong, shown in the report


def initial_state(topic, max_papers=8, llm_provider="groq", include_semantic_scholar=False) -> ResearchState:
    return ResearchState(
        topic=topic, max_papers=max_papers, llm_provider=llm_provider, include_semantic_scholar=include_semantic_scholar,
        sub_queries=[], tried_queries=[], raw_papers=[], filtered_papers=[], search_rounds=0, removed_paper_ids=[],
        human_focus_note="", paper_analyses=[], gap_analysis="", critique="", final_report="", warnings=[])
