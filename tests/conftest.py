"""A scripted language model and a small paper library, so the tests need no key and no network."""
import json
import sys
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nodes import paper_fetch  # noqa: E402
from utils import llm_factory  # noqa: E402


def paper(n, title=None):
    return {"paper_id": f"id{n}", "title": title or f"Paper {n}", "authors": ["A. One", "B. Two"], "abstract": f"Abstract {n}.",
            "url": f"https://arxiv.org/abs/{n}", "published": "2025-01-01", "source": "arxiv", "relevance_score": None}


class World:
    """What the fake model answers and the fake arXiv returns. Tests change these."""

    def __init__(self):
        self.prompts = []
        self.queries = [["q1", "q2"], ["broad 1", "broad 2"], ["wide 1"]]
        self.library = {"q1": [paper(1), paper(2)], "q2": [paper(2), paper(3), paper(4)]}
        self.scores = {}
        self.extraction = json.dumps({"contributions": ["Shows X"], "methods": ["Graph Neural Networks (GNNs)"],
                                      "limitations": ["small dataset"], "summary": "It shows X."})
        self.prose = "Nobody tests on real users [1][2]. Also see [9]."
        self.searched = []

    def reply(self, prompt):
        system, human = (m.content for m in prompt.to_messages())
        self.prompts.append((system, human))
        if "librarian" in system:
            return json.dumps(self.queries.pop(0))
        if system.startswith("Score"):
            title = human.split("Title: ")[1].split("\n")[0]
            return self.scores.get(title, '{"score": 8}')
        if system.startswith("Extract"):
            return self.extraction
        return self.prose

    def search(self, query, max_results):
        self.searched.append(query)
        found = self.library.get(query, [])
        if isinstance(found, Exception):
            raise found
        return found


@pytest.fixture
def world(monkeypatch):
    w = World()
    monkeypatch.setattr(llm_factory, "get_llm", lambda *a, **k: RunnableLambda(lambda p: AIMessage(w.reply(p))))
    monkeypatch.setattr(paper_fetch, "search_arxiv", w.search)
    return w
