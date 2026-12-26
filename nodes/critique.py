from langchain_core.prompts import ChatPromptTemplate

from graph.state import ResearchState
from utils import citations
from utils import llm_factory as llm

_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are a hard but fair peer reviewer. Assess the papers below as a group: weak evaluation, missing "
               "ablations or reproducibility, narrow assumptions or datasets, and claims stronger than the evidence. You "
               "only see summaries of abstracts, so say when something can't be judged from them. "
               + citations.RULE + "Write 2 to 4 paragraphs."),
    ("human", "Research topic: {topic}\n\nPapers:\n{papers}"),
])


def critique_node(state: ResearchState) -> dict:
    reply = (_PROMPT | llm.get_llm(state["llm_provider"])).invoke(
        {"topic": state["topic"], "papers": citations.numbered(state["paper_analyses"])})
    return {"critique": llm.text_of(reply)}
