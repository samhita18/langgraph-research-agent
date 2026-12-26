from conftest import paper

import main
from graph.checkpointer import get_checkpointer
from graph.graph_builder import build_graph
from graph.state import initial_state

CONFIG = {"configurable": {"thread_id": "t"}}


def run(**kw):
    return build_graph().invoke(initial_state("topic", **kw))


def test_report_covers_each_paper_once(world):
    s = run()
    assert [a["paper_id"] for a in s["paper_analyses"]] == ["id1", "id2", "id3", "id4"]     # id2 was found twice
    for part in ("## Summary", "## Comparison", "## Research gaps", "## Critical assessment", "### [4] Paper 4"):
        assert part in s["final_report"]


def test_citations_of_papers_that_do_not_exist_are_removed_and_reported(world):
    report = run()["final_report"]
    assert "[1][2]" in report and "[9]" not in report
    assert "removed 1 citation(s)" in report


def test_too_few_papers_leads_to_new_queries_not_the_same_ones(world):
    world.library = {"q1": [paper(1)], "broad 1": [paper(2), paper(3), paper(4)]}
    s = run()
    assert world.searched == ["q1", "q2", "broad 1", "broad 2"]
    assert "['q1', 'q2']" in world.prompts[2][0]        # the retry was told what had been tried
    assert len(s["paper_analyses"]) == 4


def test_a_paper_is_scored_only_once_over_all_rounds(world):
    world.library = {"q1": [paper(1)], "broad 1": [paper(1), paper(2)]}
    run()
    scored = [h for system, h in world.prompts if system.startswith("Score")]
    assert len(scored) == 2


def test_search_stops_after_three_rounds(world):
    world.library = {}
    s = run()
    assert s["search_rounds"] == 3
    assert "No papers were left" in s["final_report"]


def test_papers_that_cannot_be_scored_are_left_out(world):
    world.scores = {"Paper 1": "I think it is quite relevant!", "Paper 2": '{"score": 3}'}
    world.queries = [["q1", "q2"]] * 3
    s = run()
    assert [a["title"] for a in s["paper_analyses"]] == ["Paper 3", "Paper 4"]
    assert "1 papers could not be scored" in s["final_report"]


def test_failed_extraction_is_reported_and_nothing_is_invented(world):
    world.extraction = "Sorry, I can't."
    s = run()
    assert s["paper_analyses"][0]["methods"] == [] and s["paper_analyses"][0]["summary"] == "Abstract 1."
    assert "Could not extract facts from 'Paper 1'" in s["final_report"]


def test_one_failed_search_does_not_stop_the_run(world):
    world.library["q1"] = ConnectionError()
    s = run(max_papers=3)
    assert len(s["paper_analyses"]) == 3 and "arXiv search failed for 'q1'" in s["final_report"]


def test_run_pauses_for_review_and_obeys_it(world):
    g = build_graph(get_checkpointer())
    g.invoke(initial_state("topic"), CONFIG)
    assert g.get_state(CONFIG).next == ("human_review",)
    g.update_state(CONFIG, {"removed_paper_ids": ["id1", "id3"], "human_focus_note": "medical use"})
    s = g.invoke(None, CONFIG)
    assert [a["paper_id"] for a in s["paper_analyses"]] == ["id2", "id4"]
    assert any("focus on: medical use" in system for system, _ in world.prompts)


def test_removing_every_paper_means_no_analysis(world):
    g = build_graph(get_checkpointer())
    s = g.invoke(initial_state("topic"), CONFIG)
    before = len(world.prompts)
    g.update_state(CONFIG, {"removed_paper_ids": [p["paper_id"] for p in s["filtered_papers"]]})
    assert g.invoke(None, CONFIG)["paper_analyses"] == [] and len(world.prompts) == before


def test_command_line_review_rejects_bad_numbers():
    answers = iter(["7", "x", "2", "focus"])
    r = main.review([{**paper(n), "relevance_score": 8.0} for n in (1, 2)], ask=lambda _: next(answers))
    assert r == {"removed_paper_ids": ["id2"], "human_focus_note": "focus"}
