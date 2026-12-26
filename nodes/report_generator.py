from langchain_core.prompts import ChatPromptTemplate

from graph.state import ResearchState
from utils import citations
from utils import llm_factory as llm

_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Write the executive summary of a research report from the papers below: 4 to 6 sentences of plain prose. "
               + citations.RULE),
    ("human", "Topic: {topic}\n\nPapers:\n{papers}"),
])


def _cell(values) -> str:
    return values[0].replace("|", "/").replace("\n", " ") if values else "not stated"


def _bullets(name, values) -> str:
    return f"**{name}:**\n\n" + ("\n".join(f"- {v}" for v in values) if values else "- not stated in the abstract")


def report_generator_node(state: ResearchState) -> dict:
    analyses, warnings = state["paper_analyses"], list(state["warnings"])
    title = f"# Research report: {state['topic']}"
    if not analyses:
        notes = "\n".join(f"- {w}" for w in warnings)
        return {"final_report": f"{title}\n\nNo papers were left to analyse, so there is no report.\n\n{notes}".strip()}

    summary = llm.text_of((_PROMPT | llm.get_llm(state["llm_provider"])).invoke(
        {"topic": state["topic"], "papers": citations.numbered(analyses)}))
    texts = {}
    for name, text in (("Summary", summary), ("Research gaps", state["gap_analysis"]), ("Critical assessment", state["critique"])):
        texts[name], removed = citations.check(text, len(analyses))
        if removed:
            warnings.append(f"{name}: removed {removed} citation(s) of papers that don't exist.")
        if "[" not in texts[name]:
            warnings.append(f"{name}: the model cited no papers, so treat it as unsupported.")

    papers = {p["paper_id"]: p for p in state["filtered_papers"]}
    out = [title, "Written by a language model from abstracts only. Check a paper before relying on a claim about it.",
           "## Summary", texts["Summary"], "## Comparison", "\n".join(
               ["| # | Paper | Main contribution | Method | Limitation |", "|---|---|---|---|---|"]
               + [f"| {i} | {a['title'].replace('|', '/')} | {_cell(a['contributions'])} | {_cell(a['methods'])} | {_cell(a['limitations'])} |"
                  for i, a in enumerate(analyses, 1)]),
           "## Research gaps", texts["Research gaps"], "## Critical assessment", texts["Critical assessment"], "## Papers"]
    for i, a in enumerate(analyses, 1):
        p = papers[a["paper_id"]]
        authors = ", ".join(p["authors"][:3]) + (" et al." if len(p["authors"]) > 3 else "")
        out += [f"### [{i}] {a['title']}", f"{authors} ({p['published']}). {p['url']}", a["summary"],
                _bullets("Contributions", a["contributions"]), _bullets("Methods", a["methods"]),
                _bullets("Limitations", a["limitations"])]
    if state["human_focus_note"].strip():
        out += ["## Reviewer's focus", state["human_focus_note"].strip()]
    if warnings:
        out += ["## Problems during this run", "\n".join(f"- {w}" for w in warnings)]
    return {"final_report": "\n\n".join(out) + "\n", "warnings": warnings}
