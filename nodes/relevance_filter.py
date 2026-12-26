from langchain_core.prompts import ChatPromptTemplate

from graph.state import ResearchState
from utils import llm_factory as llm

THRESHOLD = 6           # out of 10
MIN_PAPERS = 4          # fewer than this triggers another search round
MAX_ROUNDS = 3

_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Score how relevant a paper is to the research topic, from 1 (unrelated) to 10 (directly about it). "
               'Reply with only JSON: {{"score": <number>}}'),
    ("human", "Research topic: {topic}\n\nTitle: {title}\n\nAbstract: {abstract}"),
])


def relevance_filter_node(state: ResearchState) -> dict:
    """Score the papers that have no score yet and keep the best ones."""
    chain = _PROMPT | llm.get_llm(state["llm_provider"], temperature=0)
    papers, failed = [], 0
    for p in state["raw_papers"]:
        if p["relevance_score"] is None:
            reply = llm.ask_json(chain, {"topic": state["topic"], "title": p["title"], "abstract": p["abstract"]},
                                 lambda d: isinstance(d, dict) and 1 <= float(d.get("score", 0)) <= 10)
            failed += reply is None
            p = {**p, "relevance_score": float(reply["score"]) if reply else None}
        papers.append(p)
    kept = sorted((p for p in papers if (p["relevance_score"] or 0) >= THRESHOLD), key=lambda p: -p["relevance_score"])
    warnings = state["warnings"] + ([f"{failed} papers could not be scored and were left out."] if failed else [])
    return {"raw_papers": papers, "filtered_papers": kept[:state["max_papers"]],
            "search_rounds": state["search_rounds"] + 1, "warnings": warnings}


def should_retry_or_continue(state: ResearchState) -> str:
    enough = len(state["filtered_papers"]) >= min(MIN_PAPERS, state["max_papers"])
    return "continue" if enough or state["search_rounds"] >= MAX_ROUNDS else "retry"
