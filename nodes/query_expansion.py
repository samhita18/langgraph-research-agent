from langchain_core.prompts import ChatPromptTemplate

from graph.state import ResearchState
from utils import llm_factory as llm

_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are a research librarian. Turn a research topic into {n} short, distinct search queries for arXiv. {extra}"
               "Reply with only a JSON list of strings."),
    ("human", "Research topic: {topic}"),
])


def query_expansion_node(state: ResearchState) -> dict:
    """First round: 4 queries. Each retry asks for broader ones and says which were already tried."""
    tried = state["tried_queries"]
    extra = f"Make them broader. These found too few papers, so don't repeat them: {tried}. " if tried else ""
    queries = llm.ask_json(_PROMPT | llm.get_llm(state["llm_provider"]),
                           {"topic": state["topic"], "n": 4, "extra": extra},
                           lambda d: isinstance(d, list) and d and all(isinstance(q, str) for q in d))
    warnings = state["warnings"]
    if queries is None:
        queries, warnings = [state["topic"]], warnings + ["Query expansion failed, so the topic itself was searched."]
    new = [q for q in queries if q not in tried][:6]
    return {"sub_queries": new, "tried_queries": tried + new, "warnings": warnings}
