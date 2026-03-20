"""
ClinicalLens — Semantic Search Page
Search over indexed clinical notes using dense vector embeddings.
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import streamlit as st


@st.cache_resource
def load_vector_store():
    try:
        from src.vector_store.embedder import ClinicalVectorStore
        vs = ClinicalVectorStore(persist_dir="./chroma_db")
        return vs
    except Exception as e:
        return None


@st.cache_resource
def get_sample_notes_for_index():
    """Generate sample notes for demonstration indexing."""
    # We will import this only when needed
    from scripts.generate_sample_data import generate_sample_notes
    return generate_sample_notes(n=30)


def render():
    st.markdown("## 🔍 Semantic Note Search")
    st.markdown('<p style="color:#94a3b8;margin-top:-8px;">Search over indexed clinical notes using BioLORD dense embeddings</p>', unsafe_allow_html=True)
    st.markdown("---")

    vs = load_vector_store()

    if vs is None:
        st.error("Vector store could not be loaded. Check your installation.")
        return

    # ── Index sample notes ─────────────────────────────────────────────────────
    col1, col2 = st.columns([3, 1])
    with col2:
        if st.button("📥 Index Sample Notes"):
            with st.spinner("Generating and indexing 30 sample notes..."):
                try:
                    notes = get_sample_notes_for_index()
                    batch = [
                        {
                            "note_id": n["note_id"],
                            "text": n["text"],
                            "metadata": {
                                "phenotype": n.get("phenotype", ""),
                                "note_type": n.get("note_type", ""),
                            }
                        }
                        for n in notes
                    ]
                    vs.add_notes_batch(batch)
                    st.success(f"✅ Indexed {len(batch)} notes!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Indexing failed: {e}")

    with col1:
        indexed = vs.count()
        st.markdown(f"""
        <div style="padding:12px 20px;background:rgba(99,102,241,0.08);border:1px solid rgba(99,102,241,0.2);
                    border-radius:10px;display:inline-block;">
            <span style="color:#94a3b8;font-size:0.85rem;">📚 Indexed notes: </span>
            <span style="color:#a78bfa;font-weight:700;font-size:1rem;">{indexed}</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Search interface ───────────────────────────────────────────────────────
    query_col, filter_col = st.columns([3, 1])
    with query_col:
        query = st.text_input(
            "Search query:",
            placeholder="e.g., patient with chest pain and diabetes on metformin...",
            label_visibility="collapsed",
        )
    with filter_col:
        phenotype_filter = st.selectbox("Filter phenotype:", [
            "All", "Cardiovascular", "Respiratory", "Endocrine", "Neurological",
            "Oncological", "Infectious", "Gastrointestinal", "Musculoskeletal",
            "Renal", "Psychiatric", "Unspecified"
        ])
        top_k = st.slider("Results:", min_value=3, max_value=20, value=8)

    search_btn = st.button("🔍 Search", use_container_width=True)

    if search_btn and query.strip():
        if indexed == 0:
            st.warning("No notes indexed yet. Click '📥 Index Sample Notes' to add demonstration notes.")
            return

        with st.spinner("Searching..."):
            results = vs.search(query, top_k=top_k)
            if phenotype_filter != "All":
                results = [
                    r for r in results
                    if r.metadata.get("phenotype", "").lower() == phenotype_filter.lower()
                ]

        if not results:
            st.info("No matching notes found. Try a different query or phenotype filter.")
            return

        st.markdown(f"**{len(results)} results** for: *\"{query}\"*")
        st.markdown("<br>", unsafe_allow_html=True)

        for i, result in enumerate(results):
            score_color = "#10b981" if result.score > 0.7 else "#f59e0b" if result.score > 0.4 else "#6b7280"
            phenotype = result.metadata.get("phenotype", "Unknown")
            note_type = result.metadata.get("note_type", "")

            with st.expander(f"#{i+1} — {result.note_id}  ·  Score: {result.score:.3f}", expanded=(i < 3)):
                meta_col, score_col = st.columns([2, 1])
                with meta_col:
                    st.markdown(f"""
                    <div style="margin-bottom:12px;">
                        <span style="background:rgba(99,102,241,0.15);border:1px solid rgba(99,102,241,0.3);
                              color:#a78bfa;padding:3px 10px;border-radius:20px;font-size:0.78rem;font-weight:600;">
                            {phenotype}
                        </span>
                        {'<span style="background:rgba(255,255,255,0.05);color:#64748b;padding:3px 10px;border-radius:20px;font-size:0.78rem;margin-left:6px;">' + note_type + '</span>' if note_type else ''}
                    </div>
                    """, unsafe_allow_html=True)
                with score_col:
                    st.markdown(f"""
                    <div style="text-align:right;">
                        <span style="color:{score_color};font-weight:700;font-size:1.1rem;">{result.score:.3f}</span>
                        <span style="color:#64748b;font-size:0.75rem;"> similarity</span>
                    </div>
                    """, unsafe_allow_html=True)

                st.markdown(f"""
                <div style="background:rgba(255,255,255,0.03);border:1px solid rgba(99,102,241,0.1);
                            border-radius:10px;padding:14px;font-size:0.85rem;line-height:1.7;
                            color:#cbd5e1;white-space:pre-wrap;">{result.text_snippet}...</div>
                """, unsafe_allow_html=True)

    elif search_btn:
        st.warning("Please enter a search query.")
    else:
        # Empty state
        st.markdown("""
        <div style="text-align:center;padding:48px 20px;color:#475569;">
            <div style="font-size:3rem;margin-bottom:12px;">🔍</div>
            <p style="font-size:1rem;color:#64748b;">Enter a clinical query to search over indexed notes.<br>
            Results are ranked by semantic similarity using dense vector embeddings.</p>
            <br>
            <p style="font-size:0.8rem;color:#374151;">
            <b style="color:#6366f1;">Example queries:</b><br>
            "STEMI patient on aspirin and statin"<br>
            "COPD exacerbation with oxygen desaturation"<br>
            "Type 2 diabetes with uncontrolled HbA1c"
            </p>
        </div>
        """, unsafe_allow_html=True)
