from pathlib import Path

from streamlit.testing.v1 import AppTest

from graph.graph_builder import build_graph
from graph.state import initial_state
from knowledge_graph.kg_builder import build_knowledge_graph, get_graph_stats
from knowledge_graph.kg_queries import get_limitations_by_papers, get_shared_methods
from knowledge_graph.kg_visualizer import build_pyvis_html, get_centrality_analysis
from utils import citations, exporters


def analysis(n, methods, limitations=()):
    return {"paper_id": f"id{n}", "title": f"Paper {n}", "contributions": [], "methods": methods,
            "limitations": list(limitations), "summary": ""}


PAPERS = [analysis(1, ["Graph Neural Networks (GNNs)"], ["small dataset"]), analysis(2, ["graph neural network"], ["Small datasets"]),
          analysis(3, ["bootstrapping"])]


def test_same_method_written_differently_connects_two_papers():
    g = build_knowledge_graph(PAPERS, "topic")
    shared = get_shared_methods(g)
    assert [(r["paper_a_title"], r["paper_b_title"]) for r in shared] == [("Paper 1", "Paper 2")]
    assert get_graph_stats(g)["methods"] == 2
    assert get_limitations_by_papers(g)[0]["paper_count"] == "2"


def test_pagerank_and_picture_are_built():
    g = build_knowledge_graph(PAPERS, "topic")
    ranked = get_centrality_analysis(g)
    assert ranked == sorted(ranked, key=lambda r: -r["importance"]) and len(ranked) == 7     # 3 papers, 2 methods, 1 limitation, topic
    assert get_graph_stats(g)["shared_methods"] == 1
    assert "Paper 3" in build_pyvis_html(g)
    assert "sharedMethodWith" in build_pyvis_html(g) and "sharedMethodWith" not in build_pyvis_html(g, show_shared=False)


def test_citation_check():
    assert citations.check("A [1, 3] and B [4].", 3) == ("A [1][3] and B.", 1)


def test_all_exports_are_written(world, tmp_path, monkeypatch):
    monkeypatch.setattr(exporters, "OUTPUT", tmp_path / "outputs")
    s = build_graph().invoke(initial_state("RAG: is it 100% <good>?"))
    s["final_report"] += "\nCost → ≤ 5 & 日本\n"
    paths = [f(s) for f in exporters.EXPORTERS.values()]
    assert paths[2].read_bytes().startswith(b"%PDF")
    assert all(p.stat().st_size > 500 for p in paths)


def test_web_app_from_topic_to_report(world):
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60).run()
    app.text_input[0].input("graph learning")
    app.button[0].click().run()
    assert len(app.checkbox) == 4
    app.checkbox[0].uncheck()
    app.button[0].click().run()
    assert not app.exception
    text = " ".join(m.value for m in app.markdown)
    assert "Research report: graph learning" in text and "### [3]" in text and "### [4]" not in text
