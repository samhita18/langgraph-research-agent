# LangGraph research agent

[![tests](https://github.com/samhita18/langgraph-research-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/samhita18/langgraph-research-agent/actions/workflows/tests.yml)

Give it a research topic. The agent searches arXiv, scores the papers, **pauses so you can choose which to keep**, then
compares them, looks for research gaps and writes a report whose claims point to numbered papers. The results also become
a knowledge graph you can query.

```mermaid
flowchart LR
  A[Think of search queries] --> B[Search arXiv]
  B --> C[Score relevance]
  C -- "fewer than 4 good papers" --> A
  C --> D{{"You choose the papers"}}
  D --> E[Extract facts]
  E --> F[Find research gaps]
  E --> G[Critique the papers]
  F --> H[Write the report]
  G --> H
```

## What makes it more than a chain of prompts

- **It retries differently.** If too few papers are relevant, it writes broader queries and is told which ones already
  failed. It stops after three rounds.
- **It really pauses.** LangGraph saves the state before the review step and resumes from it. Papers you remove are never
  analysed, and your focus note goes into the gap analysis.
- **It checks its own citations.** The model must cite papers as [1], [2]. Code removes citations of papers that don't
  exist and says so in the report.
- **It doesn't hide failures.** A failed search, an unscored paper or an unreadable reply ends up in a "Problems during this
  run" section. Nothing is filled in with made-up text.
- **The knowledge graph links papers.** Methods and limitations become RDF nodes, and "Graph Neural Networks (GNNs)" and
  "graph neural network" are the same node. SPARQL then finds papers that share them.

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env                 # add a Groq key (free), or OpenAI / Gemini
streamlit run app.py                 # web version
python main.py --topic "retrieval augmented generation" --export md,pdf
```

Tests: `python -m pytest -q`. They cover the whole graph and the web app with a scripted model and a small fake library, so
they need no key or network.

## Background

I first built this in 2026 as an internship learning project on LangGraph and knowledge graphs. This version is a rewrite.
Testing the first one showed problems that a demo doesn't:

| First version | Now |
|---|---|
| A retry searched the same queries again and found the same papers | New, broader queries |
| A paper whose score could not be read got 5/10 and passed | Left out and reported |
| When the model left a field out twice, the paper got the "method" *See abstract*, and the graph linked all such papers | Left empty and reported |
| If you removed every paper, it analysed three anyway | Stops |
| Your focus note was only printed at the end | Guides the gap analysis |
| All SPARQL queries failed with the current `rdflib` | Fixed and tested |

## Limits

- It reads **abstracts only**, so it can't judge what is only in the full paper.
- Citations are checked for existing, not for whether the paper really supports the claim. Check before you rely on one.
- The report's quality has not been measured; the tests check the agent's behaviour, not the model's writing.
- A paused run is kept in memory and lost when the program stops.

## Stack

Python · LangGraph · LangChain · Groq / OpenAI / Gemini · Streamlit · RDFLib · SPARQL · NetworkX · PyVis

[LinkedIn](https://linkedin.com/in/harisamhita)
