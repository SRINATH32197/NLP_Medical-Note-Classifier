"""
ClinicalLens — Phenotype Correlation Page
Visualizes condition co-occurrence using heatmaps and knowledge graphs.
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pyvis.network import Network
import streamlit.components.v1 as components


@st.cache_resource
def load_kg():
    from src.knowledge_graph.graph_builder import KnowledgeGraphBuilder
    kg = KnowledgeGraphBuilder()
    return kg


@st.cache_resource
def load_correlator():
    from src.knowledge_graph.correlations import PhenotypeCorrelator
    return PhenotypeCorrelator()


def render():
    st.markdown("## 📊 Phenotype Correlation Engine")
    st.markdown('<p style="color:#94a3b8;margin-top:-8px;">Discover diagnostic patterns and comorbidities using knowledge graph techniques</p>', unsafe_allow_html=True)
    st.markdown("---")

    kg = load_kg()
    correlator = load_correlator()

    if not kg:
        st.error("Knowledge graph could not be initialized.")
        return

    # ── Graph Data Generation ──────────────────────────────────────────────────
    if kg.nx_graph.number_of_nodes() < 5:
        st.info("The graph is currently empty. Run some note analyses or index sample data to build the graph.")
        if st.button("🏗️ Build Demonstration Graph"):
            from scripts.generate_sample_data import generate_sample_notes
            from src.ner.extractor import ClinicalNERExtractor
            from src.ner.negation import NegExDetector
            
            with st.spinner("Analyzing notes to build co-occurrence graph..."):
                notes = generate_sample_notes(n=30)
                ner = ClinicalNERExtractor()
                negex = NegExDetector()
                
                classified_notes = []
                all_conditions_list = []
                
                for n in notes:
                    ents = ner.extract(n["text"])
                    negex.detect_all(n["text"], ents)
                    conditions = [e.text.lower() for e in ents if e.label in ("CONDITION", "SYMPTOM") and not e.negated]
                    all_conditions_list.append(conditions)
                    classified_notes.append({
                        "note_id": n["note_id"],
                        "entities": ents,
                        "phenotype": n.get("phenotype", ""),
                    })
                
                kg.build_cooccurrence_graph(classified_notes, min_cooccurrence=1)
                correlator.fit(all_conditions_list)
                st.success("✅ Graph built with 30 notes!")
                st.rerun()
        return

    # ── Dashboard Layout ───────────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs(["🔥 Co-occurrence Heatmap", "🕸️ Interactive Graph", "📈 Correlation Metrics"])

    with tab1:
        st.markdown('<div class="section-header">Condition Co-occurrence Heatmap</div>', unsafe_allow_html=True)
        top_n = st.slider("Show Top N Conditions:", 10, 30, 20)
        labels, matrix = kg.get_cooccurrence_matrix(top_n=top_n)
        
        if labels:
            df = pd.DataFrame(matrix, index=labels, columns=labels)
            fig = px.imshow(
                df,
                labels=dict(x="Condition B", y="Condition A", color="Co-occurrence Count"),
                color_continuous_scale="Viridis",
                aspect="auto",
            )
            fig.update_layout(
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font_color="#94a3b8",
                width=800,
                height=700,
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Not enough data for heatmap.")

    with tab2:
        st.markdown('<div class="section-header">SNOMED-CT Relationship Web</div>', unsafe_allow_html=True)
        st.markdown('<p style="font-size:0.8rem;color:#64748b;">Nodes represent conditions; edges represent clinical co-occurrence observed in notes.</p>', unsafe_allow_html=True)
        
        # PyVis interactive graph
        try:
            net = Network(height="600px", width="100%", bgcolor="#0d1117", font_color="#e2e8f0")
            graph_data = kg.get_graph_data(max_nodes=50)
            
            for node in graph_data["nodes"]:
                size = 15 + (node["degree"] * 2)
                net.add_node(node["id"], label=node["name"], title=f"Type: {node['node_type']}\nDegree: {node['degree']}", size=size, color="#6366f1")
            
            for edge in graph_data["edges"]:
                net.add_edge(edge["source"], edge["target"], value=edge["weight"], title=f"Weight: {edge['weight']}\nEvidence: {edge['evidence_count']}")
            
            net.toggle_physics(True)
            path = "tmp_graph.html"
            net.save_graph(path)
            
            with open(path, "r", encoding="utf-8") as f:
                html = f.read()
            components.html(html, height=620)
            os.remove(path)
        except Exception as e:
            st.error(f"Graph visualization failed: {e}")

    with tab3:
        st.markdown('<div class="section-header">Statistical Correlation metrics (NPMI / Lift)</div>', unsafe_allow_html=True)
        corrs = correlator.get_top_cooccurrences(top_n=40)
        
        if corrs:
            corr_data = [
                {
                    "Pair": f"{c.condition_a} ↔ {c.condition_b}",
                    "Co-count": c.co_count,
                    "NPMI": c.npmi,
                    "Jaccard": c.jaccard,
                    "Lift": c.lift,
                }
                for c in corrs
            ]
            df_corr = pd.DataFrame(corr_data)
            st.dataframe(df_corr, use_container_width=True, hide_index=True)
            
            # Bubble chart
            fig_bubble = px.scatter(
                df_corr, x="NPMI", y="Lift", size="Co-count", color="Jaccard",
                hover_name="Pair", title="Correlation Analysis: NPMI vs Lift",
                color_continuous_scale="Magma"
            )
            fig_bubble.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font_color="#94a3b8")
            st.plotly_chart(fig_bubble, use_container_width=True)
        else:
            st.info("Run more analyses to see statistical correlations.")
