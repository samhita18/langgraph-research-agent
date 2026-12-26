"""Command-line version.

    python main.py --topic "retrieval augmented generation"
    python main.py --topic "graph neural networks" --max-papers 10 --no-human --export md,json,pdf
"""
import argparse
import uuid

from dotenv import load_dotenv
from rich.console import Console
from rich.markdown import Markdown

from graph.checkpointer import get_checkpointer
from graph.graph_builder import build_graph
from graph.state import initial_state
from utils.exporters import EXPORTERS

console = Console()


def review(papers, ask=console.input):
    """Let the user drop papers and add a focus note. Returns the state update."""
    for i, p in enumerate(papers, 1):
        console.print(f"  {i}. ({p['relevance_score']:.0f}/10) {p['title']}", highlight=False)
    while True:
        raw = ask("\nNumbers to remove, e.g. 1,3 (Enter keeps all): ").strip()
        try:
            numbers = {int(n) for n in raw.split(",")} if raw else set()
        except ValueError:
            numbers = {0}
        if all(1 <= n <= len(papers) for n in numbers):
            break
        console.print(f"[red]Please use numbers from 1 to {len(papers)}, separated by commas.[/red]")
    return {"removed_paper_ids": [papers[n - 1]["paper_id"] for n in numbers],
            "human_focus_note": ask("What should the analysis focus on? (Enter to skip): ").strip()}


def run(topic, provider="groq", max_papers=8, semantic_scholar=False, human=True, exports=("md",)):
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    graph = build_graph(get_checkpointer() if human else None)
    console.print("Searching and scoring papers...")
    state = graph.invoke(initial_state(topic, max_papers, provider, semantic_scholar), config)
    if human:
        if state["filtered_papers"]:
            graph.update_state(config, review(state["filtered_papers"]))
        console.print("Analysing the papers and writing the report...")
        state = graph.invoke(None, config)
    console.print(Markdown(state["final_report"]))
    for fmt in exports:
        console.print(f"Saved {EXPORTERS[fmt](state)}")
    return state


if __name__ == "__main__":
    load_dotenv()
    a = argparse.ArgumentParser(description="Finds, analyses and compares research papers on a topic")
    a.add_argument("--topic", required=True)
    a.add_argument("--provider", default="groq", choices=["groq", "openai", "gemini"])
    a.add_argument("--max-papers", type=int, default=8)
    a.add_argument("--semantic-scholar", action="store_true", help="also search Semantic Scholar")
    a.add_argument("--no-human", action="store_true", help="skip the review step")
    a.add_argument("--export", default="md", help="md, json and/or pdf, separated by commas")
    x = a.parse_args()
    formats = [f.strip() for f in x.export.split(",")]
    if unknown := set(formats) - set(EXPORTERS):
        a.error(f"unknown export format: {', '.join(unknown)}")
    run(x.topic, x.provider, x.max_papers, x.semantic_scholar, not x.no_human, formats)
