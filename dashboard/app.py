"""
ClinicalLens — Streamlit Dashboard
Multi-page clinical NLP interface with entity highlighting,
phenotype heatmap, co-occurrence graph, and semantic search.
"""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
from streamlit_option_menu import option_menu

# ─── Page config ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ClinicalLens",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Global CSS ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Premium Full Dark Theme */
    .stApp {
        background: radial-gradient(circle at 20% 20%, #0d1117 0%, #000000 100%);
        color: #e2e8f0;
    }

    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: #000000 !important;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }

    /* Cards - Premium Glassmorphism */
    .metric-card {
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 24px;
        text-align: center;
        backdrop-filter: blur(12px);
        box-shadow: 0 4px 30px rgba(0, 0, 0, 0.5);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    }
    .metric-card:hover {
        background: rgba(255, 255, 255, 0.04);
        transform: translateY(-5px);
        border-color: rgba(99, 102, 241, 0.4);
        box-shadow: 0 10px 40px rgba(0, 0, 0, 0.8), 0 0 15px rgba(99, 102, 241, 0.2);
    }
    .metric-value {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #818cf8, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: -1px;
    }
    .metric-label {
        font-size: 0.8rem;
        color: #64748b;
        margin-top: 8px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    /* Entity badges - Refined Colors */
    .entity-CONDITION   { background: rgba(239, 68, 68, 0.1);  border: 1px solid rgba(239, 68, 68, 0.4); color: #f87171; padding: 3px 10px; border-radius: 6px; font-size: 0.75rem; font-weight: 600; display: inline-block; margin: 3px; }
    .entity-SYMPTOM     { background: rgba(245, 158, 11, 0.1); border: 1px solid rgba(245, 158, 11, 0.4); color: #fbbf24; padding: 3px 10px; border-radius: 6px; font-size: 0.75rem; font-weight: 600; display: inline-block; margin: 3px; }
    .entity-MEDICATION  { background: rgba(59, 130, 246, 0.1); border: 1px solid rgba(59, 130, 246, 0.4); color: #60a5fa; padding: 3px 10px; border-radius: 6px; font-size: 0.75rem; font-weight: 600; display: inline-block; margin: 3px; }
    .entity-PROCEDURE   { background: rgba(168, 85, 247, 0.1); border: 1px solid rgba(168, 85, 247, 0.4); color: #c084fc; padding: 3px 10px; border-radius: 6px; font-size: 0.75rem; font-weight: 600; display: inline-block; margin: 3px; }
    .entity-LAB_VALUE   { background: rgba(34, 197, 94, 0.1);  border: 1px solid rgba(34, 197, 94, 0.4); color: #4ade80; padding: 3px 10px; border-radius: 6px; font-size: 0.75rem; font-weight: 600; display: inline-block; margin: 3px; }
    .entity-ANATOMY     { background: rgba(236, 72, 153, 0.1); border: 1px solid rgba(236, 72, 153, 0.4); color: #f472b6; padding: 3px 10px; border-radius: 6px; font-size: 0.75rem; font-weight: 600; display: inline-block; margin: 3px; }
    .entity-NEGATED     { background: rgba(100, 116, 139, 0.1); border: 1px solid rgba(100, 116, 139, 0.3); color: #94a3b8; padding: 3px 10px; border-radius: 6px; font-size: 0.75rem; font-weight: 600; display: inline-block; margin: 3px; text-decoration: line-through; opacity: 0.7; }

    /* Section headers */
    .section-header {
        font-size: 0.95rem;
        font-weight: 700;
        color: #f1f5f9;
        margin-bottom: 20px;
        padding-left: 10px;
        border-left: 3px solid #6366f1;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    /* Confidence bar */
    .confidence-bar {
        height: 6px;
        border-radius: 3px;
        background: linear-gradient(90deg, #4f46e5, #7c3aed);
        box-shadow: 0 0 10px rgba(99, 102, 241, 0.4);
    }
    .confidence-bg {
        height: 6px;
        border-radius: 3px;
        background: rgba(255, 255, 255, 0.05);
        overflow: hidden;
    }

    /* ICD badge */
    .icd-badge {
        background: linear-gradient(135deg, #6366f1, #8b5cf6);
        color: white;
        padding: 6px 16px;
        border-radius: 20px;
        font-size: 0.9rem;
        font-weight: 600;
        display: inline-block;
    }

    /* Logo */
    .logo-text {
        font-size: 1.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #6366f1, #a855f7, #ec4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    /* Streamlit elements override */
    .stTextArea textarea {
        background: rgba(255,255,255,0.05) !important;
        border: 1px solid rgba(99,102,241,0.3) !important;
        border-radius: 12px !important;
        color: #e2e8f0 !important;
        font-family: 'Inter', sans-serif !important;
    }
    .stButton > button {
        background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        padding: 0.5rem 1.5rem !important;
        transition: all 0.2s ease !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(99,102,241,0.4) !important;
    }
    div[data-testid="stSelectbox"] select,
    div[data-testid="stSelectbox"] div {
        background: rgba(255,255,255,0.05) !important;
        border: 1px solid rgba(99,102,241,0.3) !important;
        border-radius: 8px !important;
    }
    .stSpinner > div {
        border-top-color: #6366f1 !important;
    }
    hr { border-color: rgba(99,102,241,0.2) !important; }
</style>
""", unsafe_allow_html=True)


# ─── Sidebar Navigation ───────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="logo-text">🏥 ClinicalLens</div>', unsafe_allow_html=True)
    st.markdown('<p style="color:#94a3b8;font-size:0.8rem;margin-top:4px;">Clinical NLP Classifier v0.1</p>', unsafe_allow_html=True)
    st.markdown("---")

    selected = option_menu(
        menu_title=None,
        options=["Analyze Note", "Semantic Search", "Phenotype Graph"],
        icons=["clipboard2-pulse", "search", "diagram-3"],
        menu_icon="cast",
        default_index=0,
        styles={
            "container": {"padding": "0", "background-color": "transparent"},
            "icon": {"color": "#6366f1", "font-size": "16px"},
            "nav-link": {
                "font-size": "14px",
                "text-align": "left",
                "margin": "2px 0",
                "color": "#94a3b8",
                "border-radius": "8px",
            },
            "nav-link-selected": {
                "background": "linear-gradient(135deg, rgba(99,102,241,0.2), rgba(139,92,246,0.15))",
                "color": "#e2e8f0",
                "font-weight": "600",
                "border": "1px solid rgba(99,102,241,0.3)",
            },
        },
    )

    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.75rem; color:#64748b;'>
    <b style='color:#6366f1;'>Entity Legend</b><br><br>
    <span class='entity-CONDITION'>CONDITION</span><br>
    <span class='entity-SYMPTOM'>SYMPTOM</span><br>
    <span class='entity-MEDICATION'>MEDICATION</span><br>
    <span class='entity-PROCEDURE'>PROCEDURE</span><br>
    <span class='entity-LAB_VALUE'>LAB VALUE</span><br>
    <span class='entity-ANATOMY'>ANATOMY</span><br>
    <span class='entity-NEGATED'>NEGATED</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<p style="color:#475569;font-size:0.7rem;text-align:center;">⚠️ Research prototype only.<br>Not for clinical use.</p>', unsafe_allow_html=True)


# ─── Page routing ─────────────────────────────────────────────────────────────────
if selected == "Analyze Note":
    from dashboard.pages import classify_page
    classify_page.render()
elif selected == "Semantic Search":
    from dashboard.pages import search_page
    search_page.render()
elif selected == "Phenotype Graph":
    from dashboard.pages import phenotype_page
    phenotype_page.render()
