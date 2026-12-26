"""Web version: streamlit run app.py"""
import json
import uuid

import streamlit as st
from dotenv import load_dotenv

from graph.checkpointer import get_checkpointer
from graph.graph_builder import build_graph
from graph.state import initial_state
from kg_explorer import render_kg_explorer
from utils.exporters import as_json, pdf_bytes

load_dotenv()
st.set_page_config(page_title="Research agent", layout="wide")

STEPS = {"query_expansion": "Think of search queries", "paper_fetch": "Search for papers", "relevance_filter": "Score relevance",
         "human_review": "Your review", "deep_extract": "Extract the facts", "run_gap_analysis": "Find research gaps",
         "run_critique": "Critique the papers", "report_generator": "Write the report"}
s = st.session_state
# The graph and its memory must survive Streamlit reruns, or the paused run is lost
s.setdefault("stage", "start")


def describe(node, update):
    """One line about what a step did."""
    if node == "query_expansion":
        return "; ".join(update["sub_queries"])
    if node == "paper_fetch":
        return f"{len(update['raw_papers'])} different papers so far"
    if node == "relevance_filter":
        return f"kept {len(update['filtered_papers'])} papers"
    if node == "deep_extract":
        return f"read {len(update['paper_analyses'])} abstracts"
    return "done"


def advance(value):
    """Run the graph until it pauses or ends, listing each step as it finishes."""
    with st.status("Working...", expanded=True) as box:
        for event in s.graph.stream(value, s.config, stream_mode="updates"):
            for node, update in event.items():
                if node in STEPS:
                    st.write(f"**{STEPS[node]}:** {describe(node, update or {})}")
        box.update(label="Finished", state="complete", expanded=False)
    snapshot = s.graph.get_state(s.config)
    s.result = snapshot.values
    s.stage = "review" if snapshot.next else "done"


def try_to(action, value):
    try:
        action(value)
    except Exception as e:      # bad key, rate limit, no network: show it and let the user start again
        s.stage, s.error = "failed", f"{type(e).__name__}: {e}"
    st.rerun()


st.title("Research agent")

if s.stage == "start":
    st.write("Give it a topic. It searches arXiv, lets you choose the papers, then compares them and looks for gaps.")
    with st.form("topic"):
        topic = st.text_input("Research topic", placeholder="retrieval augmented generation evaluation")
        a, b, c = st.columns(3)
        provider = a.selectbox("Language model", ["groq", "openai", "gemini"])
        max_papers = b.slider("Papers to analyse, at most", 3, 15, 6)
        scholar = c.checkbox("Also search Semantic Scholar")
        if st.form_submit_button("Find papers", type="primary") and topic.strip():
            s.graph = build_graph(get_checkpointer())
            s.config = {"configurable": {"thread_id": str(uuid.uuid4())}}
            try_to(advance, initial_state(topic.strip(), max_papers, provider, scholar))

elif s.stage == "review":
    papers = s.result["filtered_papers"]
    st.subheader(f"Choose from {len(papers)} papers" if papers else "No relevant papers found")
    for w in s.result["warnings"]:
        st.warning(w)
    with st.form("review"):
        keep = {p["paper_id"]: st.checkbox(f"{p['title']} ({p['relevance_score']:.0f}/10, {p['published']})", value=True,
                                           key=p["paper_id"], help=p["abstract"]) for p in papers}
        note = st.text_input("What should the analysis focus on? (optional)")
        if st.form_submit_button("Analyse these papers" if papers else "Finish", type="primary"):
            s.graph.update_state(s.config, {"removed_paper_ids": [k for k, v in keep.items() if not v], "human_focus_note": note})
            try_to(advance, None)

elif s.stage == "failed":
    st.error(s.error)

elif s.stage == "done":
    report, graph_tab = st.tabs(["Report", "Knowledge graph"])
    with report:
        a, b, c = st.columns(3)
        a.download_button("Download Markdown", s.result["final_report"], "report.md")
        b.download_button("Download JSON", json.dumps(as_json(s.result), indent=2), "report.json")
        c.download_button("Download PDF", pdf_bytes(s.result["final_report"]), "report.pdf")
        st.markdown(s.result["final_report"])
    with graph_tab:
        if s.result["paper_analyses"]:
            render_kg_explorer(s.result)
        else:
            st.info("There are no papers to draw.")

if s.stage != "start" and st.button("New topic"):
    s.clear()
    st.rerun()
