"""
kg_explorer.py
──────────────
Standalone Streamlit page for exploring the Research Knowledge Graph.

Run with:  streamlit run kg_explorer.py

Or integrate into the main app by calling render_kg_explorer(final_state)
from app.py after report generation.

Features:
  1. Live interactive graph visualization (PyVis)
  2. SPARQL queries — shared methods, shared limitations, most connected papers
  3. Graph statistics — triple count, node types
  4. PageRank centrality — which concepts are most important
  5. RDF export — download the graph as Turtle (.ttl)
"""

import streamlit as st
import json


def render_kg_explorer(final_state: dict = None):
    """
    Main render function.
    Pass final_state from the research agent, or load from JSON for standalone mode.
    """
    from knowledge_graph.kg_builder import build_knowledge_graph, get_graph_stats
    from knowledge_graph.kg_queries import (
        get_all_papers, get_all_methods, get_shared_methods,
        get_shared_limitations, get_all_contributions,
        get_most_connected, get_limitations_by_papers,
    )
    from knowledge_graph.kg_visualizer import build_pyvis_html, get_centrality_analysis

    st.header("Knowledge graph")
    st.caption("Every paper, contribution, method and limitation as RDF triples you can query with SPARQL")

    # ── Load data ─────────────────────────────────────────────────────────────
    if final_state is None:
        st.info("No research agent session found. Upload a JSON export from the research agent.")
        uploaded = st.file_uploader("Upload report.json", type="json")
        if not uploaded:
            st.stop()
        data = json.load(uploaded)
        paper_analyses = data.get("papers", [])
        topic = data.get("topic", "Research Topic")
    else:
        paper_analyses = final_state.get("paper_analyses", [])
        topic = final_state.get("topic", "Research Topic")

    if not paper_analyses:
        st.error("No paper analyses found. Run the research agent first.")
        st.stop()

    # ── Build KG ──────────────────────────────────────────────────────────────
    with st.spinner("Building knowledge graph from paper analyses..."):
        g = build_knowledge_graph(paper_analyses, topic)
        stats = get_graph_stats(g)

    # ── Stats bar ─────────────────────────────────────────────────────────────
    st.markdown("---")
    col1, col2, col3, col4, col5, col6 = st.columns(6)
    col1.metric("Total Triples", stats["total_triples"])
    col2.metric("Papers", stats["papers"])
    col3.metric("Contributions", stats["contributions"])
    col4.metric("Methods", stats["methods"])
    col5.metric("Limitations", stats["limitations"])
    col6.metric("Cross-paper Links", stats["shared_methods"] + stats["shared_limitations"])

    st.markdown("---")

    # ── Tabs ──────────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Interactive Graph",
        "SPARQL Queries",
        "Cross-paper Analysis",
        "Graph Analytics",
        "Export",
    ])

    # ── Tab 1: Interactive Graph ───────────────────────────────────────────────
    with tab1:
        st.markdown("### Interactive Knowledge Graph")
        st.caption("Click and drag nodes. Scroll to zoom. Hover for details. Purple = Paper, Blue = Method, Green = Contribution, Red = Limitation, Gold = Topic.")

        col_legend, col_controls = st.columns([2, 1])
        with col_legend:
            st.markdown("""
            | Colour | Node Type | Meaning |
            |--------|-----------|---------|
            | 🟣 Purple | ResearchPaper | An analysed paper |
            | 🔵 Blue | Method | A technique used by a paper |
            | 🟢 Green | Contribution | What a paper contributes |
            | 🔴 Red | Limitation | A weakness of a paper |
            | 🟡 Gold | ResearchTopic | The search topic |
            """)
        with col_controls:
            show_shared = st.checkbox("Show cross-paper edges", value=True)
            graph_height = st.slider("Graph height (px)", 400, 900, 650)

        # Build and render PyVis graph
        try:
            html_content = build_pyvis_html(g, height=f"{graph_height}px", show_shared=show_shared)
            st.iframe(html_content, height=graph_height + 20)
        except Exception as e:
            st.error(f"Graph rendering failed: {e}")
            st.info("Make sure pyvis is installed: pip install pyvis")

    # ── Tab 2: SPARQL Queries ─────────────────────────────────────────────────
    with tab2:
        st.markdown("### SPARQL Query Results")
        st.caption("These queries traverse the RDF graph directly — no LLM involved. Pure graph traversal.")

        query_choice = st.selectbox("Select a query", [
            "All papers",
            "All methods used",
            "All contributions",
            "Most common limitations",
        ])

        if query_choice == "All papers":
            results = get_all_papers(g)
            st.markdown(f"**{len(results)} papers in the graph**")
            for r in results:
                st.markdown(f"• {r.get('title', r)}")

        elif query_choice == "All methods used":
            results = get_all_methods(g)
            st.markdown(f"**{len(results)} paper-method relationships**")
            import pandas as pd
            if results:
                df = pd.DataFrame(results)
                df.columns = ["Paper", "Method"]
                st.dataframe(df, width="stretch")

        elif query_choice == "All contributions":
            results = get_all_contributions(g)
            st.markdown(f"**{len(results)} contributions extracted**")
            import pandas as pd
            if results:
                df = pd.DataFrame(results)
                df.columns = ["Paper", "Contribution"]
                st.dataframe(df, width="stretch")

        elif query_choice == "Most common limitations":
            results = get_limitations_by_papers(g)
            st.markdown("**How many papers admit each limitation**")
            import pandas as pd
            if results:
                df = pd.DataFrame(results)
                df.columns = ["Limitation", "Papers affected"]
                st.dataframe(df, width="stretch")
                recurring = [r for r in results if int(r.get("paper_count", 0)) > 1]
                if recurring:
                    st.info(f"{len(recurring)} limitations appear in more than one paper.")

        # ── Custom SPARQL ─────────────────────────────────────────────────────
        st.markdown("---")
        st.markdown("#### Write your own SPARQL query")
        st.caption("Prefix kg: is bound to http://research-agent.io/kg/")
        custom_sparql = st.text_area("SPARQL", value="""PREFIX kg: <http://research-agent.io/kg/>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

SELECT ?paper_title ?method_label
WHERE {
    ?paper rdf:type kg:ResearchPaper .
    ?paper rdfs:label ?paper_title .
    ?paper kg:usesMethod ?method .
    ?method rdfs:label ?method_label .
}
LIMIT 10""", height=180)

        if st.button("Run SPARQL", type="primary"):
            from knowledge_graph.kg_queries import run_query
            import pandas as pd
            results = run_query(g, custom_sparql)
            if results and "error" not in results[0]:
                st.dataframe(pd.DataFrame(results), width="stretch")
            elif results:
                st.error(results[0].get("error"))
            else:
                st.info("No results returned.")

    # ── Tab 3: Cross-paper Analysis ───────────────────────────────────────────
    with tab3:
        st.markdown("### Cross-paper Connections")
        st.caption("Papers that share a method or a limitation. The LLM extracts them; the links come from the graph.")

        col_a, col_b = st.columns(2)

        with col_a:
            st.markdown("####  Shared Methods")
            st.caption("Papers using the same methodology — potential for direct comparison")
            shared_m = get_shared_methods(g)
            if shared_m:
                import pandas as pd
                df = pd.DataFrame(shared_m)
                df.columns = ["Paper A", "Shared Method", "Paper B"]
                st.dataframe(df, width="stretch")
                st.success(f"{len(shared_m)} shared method connections found")
            else:
                st.info("No shared methods found between papers.")

        with col_b:
            st.markdown("####  Shared Limitations")
            st.caption("Papers that admit the same limitation")
            shared_l = get_shared_limitations(g)
            if shared_l:
                import pandas as pd
                df = pd.DataFrame(shared_l)
                df.columns = ["Paper A", "Shared Limitation", "Paper B"]
                st.dataframe(df, width="stretch")
                st.success(f"{len(shared_l)} shared limitation connections found")
            else:
                st.info("No shared limitations found between papers.")

        st.markdown("---")
        st.markdown("####  Most Connected Papers")
        st.caption("Papers with the most shared methods and limitations with other papers")
        connected = get_most_connected(g)
        if connected:
            import pandas as pd
            df = pd.DataFrame(connected)
            df.columns = ["Paper", "Cross-paper Connections"]
            df = df.sort_values("Cross-paper Connections", ascending=False)
            st.dataframe(df, width="stretch")

    # ── Tab 4: Graph Analytics ─────────────────────────────────────────────────
    with tab4:
        st.markdown("### Graph Analytics — PageRank Centrality")
        st.caption("PageRank scores how connected each node is. With a handful of papers it mostly reflects which papers list the most items.")

        centrality = get_centrality_analysis(g)
        if centrality:
            import pandas as pd
            df = pd.DataFrame(centrality)
            df.columns = ["Concept", "Type", "Importance Score"]
            df = df.sort_values("Importance Score", ascending=False)

            # Colour-code by type
            st.dataframe(df, width="stretch")

            st.markdown("---")
            st.markdown("**Interpretation:**")
            if len(df) > 0:
                top = df.iloc[0]
                st.markdown(f"• The most central concept is **{top['Concept']}** (type: {top['Type']}) — this is the most interconnected idea in your research graph.")
            methods_df = df[df["Type"] == "Method"]
            if len(methods_df) > 0:
                st.markdown(f"• Most important method: **{methods_df.iloc[0]['Concept']}**")
            limits_df = df[df["Type"] == "Limitation"]
            if len(limits_df) > 0:
                st.markdown(f"• Most central limitation: **{limits_df.iloc[0]['Concept']}**.")
        else:
            st.info("Install networkx for centrality analysis: pip install networkx")

    # ── Tab 5: Export ─────────────────────────────────────────────────────────
    with tab5:
        st.markdown("### Export Knowledge Graph")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Turtle (.ttl)")
            st.caption("Standard RDF serialization format. Load into any triple store (GraphDB, Stardog, Apache Jena).")
            ttl = g.serialize(format="turtle")
            st.download_button(
                "Download as Turtle (.ttl)",
                ttl,
                "research_knowledge_graph.ttl",
                "text/turtle",
            )
            st.code(ttl[:800] + "\n...", language="turtle")

        with col2:
            st.markdown("#### JSON-LD")
            st.caption("JSON-based RDF format. Easy to integrate with web applications.")
            try:
                jsonld = g.serialize(format="json-ld", indent=2)
                st.download_button(
                    "Download as JSON-LD",
                    jsonld,
                    "research_knowledge_graph.jsonld",
                    "application/json",
                )
            except Exception:
                st.info("JSON-LD export requires rdflib-jsonld: pip install rdflib-jsonld")


# ── Standalone mode ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    render_kg_explorer()
