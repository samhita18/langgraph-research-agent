from langgraph.graph import END, START, StateGraph

from graph.state import ResearchState
from nodes.critique import critique_node
from nodes.deep_extract import deep_extract_node
from nodes.gap_analysis import gap_analysis_node
from nodes.paper_fetch import paper_fetch_node
from nodes.query_expansion import query_expansion_node
from nodes.relevance_filter import relevance_filter_node, should_retry_or_continue
from nodes.report_generator import report_generator_node


def human_review_node(state: ResearchState) -> dict:
    """The graph pauses before this node. The reviewer's choices are already in the state when it runs."""
    removed = set(state["removed_paper_ids"])
    return {"filtered_papers": [p for p in state["filtered_papers"] if p["paper_id"] not in removed]}


def anything_left(state: ResearchState) -> str:
    return "analyse" if state["filtered_papers"] else "nothing"


def build_graph(checkpointer=None):
    """With a checkpointer the run pauses for human review; without one it goes straight through."""
    g = StateGraph(ResearchState)
    g.add_node("query_expansion", query_expansion_node)
    g.add_node("paper_fetch", paper_fetch_node)
    g.add_node("relevance_filter", relevance_filter_node)
    g.add_node("human_review", human_review_node)
    g.add_node("deep_extract", deep_extract_node)
    g.add_node("run_gap_analysis", gap_analysis_node)
    g.add_node("run_critique", critique_node)
    g.add_node("report_generator", report_generator_node)

    g.add_edge(START, "query_expansion")
    g.add_edge("query_expansion", "paper_fetch")
    g.add_edge("paper_fetch", "relevance_filter")
    # too few papers: think of new, broader queries (searching the old ones again would find the same papers)
    g.add_conditional_edges("relevance_filter", should_retry_or_continue,
                            {"retry": "query_expansion", "continue": "human_review"})
    g.add_conditional_edges("human_review", anything_left, {"analyse": "deep_extract", "nothing": "report_generator"})
    # the gap analysis and the critique don't need each other, so they run at the same time
    g.add_edge("deep_extract", "run_gap_analysis")
    g.add_edge("deep_extract", "run_critique")
    g.add_edge(["run_gap_analysis", "run_critique"], "report_generator")
    g.add_edge("report_generator", END)
    return g.compile(checkpointer=checkpointer, interrupt_before=["human_review"] if checkpointer else None)
