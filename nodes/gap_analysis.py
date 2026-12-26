from langchain_core.prompts import ChatPromptTemplate

from graph.state import ResearchState
from utils import citations
from utils import llm_factory as llm

_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are a senior researcher writing a gap analysis of the papers below. Cover: open problems none of them "
               "address, methods that are missing, contradictions between papers, and what a follow-up study should test. "
               + citations.RULE + "Write 3 to 5 paragraphs of plain prose. {focus}"),
    ("human", "Research topic: {topic}\n\nPapers:\n{papers}"),
])


def gap_analysis_node(state: ResearchState) -> dict:
    note = state["human_focus_note"].strip()
    reply = (_PROMPT | llm.get_llm(state["llm_provider"])).invoke(
        {"topic": state["topic"], "papers": citations.numbered(state["paper_analyses"]),
         "focus": f"The reader asked to focus on: {note}" if note else ""})
    return {"gap_analysis": llm.text_of(reply)}
