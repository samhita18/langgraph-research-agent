from langchain_core.prompts import ChatPromptTemplate

from graph.state import PaperAnalysis, ResearchState
from utils import llm_factory as llm

LISTS = ("contributions", "methods", "limitations")

_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Extract facts from a paper's abstract. Use only what the abstract says; leave a list empty if it says nothing.\n"
               "Reply with only JSON with these keys:\n"
               "  contributions: up to 4 short sentences\n"
               "  methods: up to 4 standard technique names of 1 to 4 words, e.g. \"contrastive learning\"\n"
               "  limitations: up to 3 weaknesses the abstract admits, as short names of 1 to 5 words\n"
               "  summary: 3 to 5 sentences"),
    ("human", "Title: {title}\n\nAbstract: {abstract}"),
])


def _valid(d) -> bool:
    return (isinstance(d, dict) and isinstance(d.get("summary"), str)
            and all(isinstance(d.get(k), list) and all(isinstance(v, str) for v in d[k]) for k in LISTS))


def deep_extract_node(state: ResearchState) -> dict:
    chain = _PROMPT | llm.get_llm(state["llm_provider"], temperature=0)
    analyses, warnings = [], list(state["warnings"])
    for p in state["filtered_papers"]:
        d = llm.ask_json(chain, {"title": p["title"], "abstract": p["abstract"]}, _valid)
        if d is None:
            warnings.append(f"Could not extract facts from '{p['title']}'; only its abstract is shown.")
            d = {"contributions": [], "methods": [], "limitations": [], "summary": p["abstract"]}
        analyses.append(PaperAnalysis(paper_id=p["paper_id"], title=p["title"], summary=d["summary"],
                                      **{k: [v.strip() for v in d[k] if v.strip()] for k in LISTS}))
    return {"paper_analyses": analyses, "warnings": warnings}
