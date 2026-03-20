"""
ClinicalLens — Classify Page
Full pipeline: de-identify → NER → negation → UMLS → classify.
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import streamlit as st
import time
from dashboard.components import entity_highlighter

# ─── Sample Notes ─────────────────────────────────────────────────────────────────
SAMPLE_NOTES = {
    "Cardiovascular — Discharge Summary": """
DISCHARGE SUMMARY
Patient: John D., 67 y/o male, MRN: 123456789
Admission Date: 01/15/2025  Discharge Date: 01/22/2025

CHIEF COMPLAINT: Acute chest pain and shortness of breath.

HISTORY OF PRESENT ILLNESS:
The patient is a 67-year-old male with a history of hypertension, type 2 diabetes mellitus, 
and hyperlipidemia who presented to the emergency department with acute onset chest pain 
radiating to the left arm, associated with diaphoresis and shortness of breath for 2 hours. 
Denies fever, chills, or cough. No prior history of myocardial infarction.

PAST MEDICAL HISTORY:
1. Hypertension — on lisinopril 10mg daily
2. Type 2 Diabetes — on metformin 1000mg twice daily
3. Hyperlipidemia — on atorvastatin 40mg nightly
4. Coronary artery disease — history of PCI in 2021

PHYSICAL EXAMINATION:
BP: 158/92 mmHg, HR: 96 bpm, RR: 20/min, SpO2: 94% on room air, Temp: 98.6°F
Cardiovascular: Regular rhythm, S3 gallop present, no murmurs. 
No evidence of peripheral edema. No signs of DVT.

LABORATORY VALUES:
Troponin I: 2.8 ng/mL (elevated), BNP: 640 pg/mL (elevated)
WBC: 11.2 k/uL, HGB: 13.4 g/dL, Creatinine: 1.1 mg/dL, Glucose: 210 mg/dL
HbA1c: 8.2%

ASSESSMENT AND PLAN:
1. STEMI — emergent catheterization performed, drug-eluting stent placed in LAD
2. Hypertension — continue lisinopril, add amlodipine 5mg
3. Diabetes — continue metformin, endocrine consult placed
4. Hyperlipidemia — increase atorvastatin to 80mg

Patient was discharged in stable condition with cardiology follow-up in 1 week.
""",

    "Respiratory — Physician Note": """
PHYSICIAN PROGRESS NOTE
Date: 03/10/2025

Patient is a 54-year-old female presenting with worsening dyspnea, productive cough 
with yellow sputum for 5 days, and low-grade fever of 101.2°F.

PMH: COPD (GOLD Stage III), asthma since childhood, hypertension.
No history of pneumonia in the past year. No hemoptysis. No weight loss.
Patient denies chest pain. Denies palpitations.

Current medications: albuterol inhaler PRN, fluticasone/salmeterol 250/50 BID, 
lisinopril 5mg daily, furosemide 40mg daily.

EXAM: Diminished breath sounds bilateral lower lobes. Expiratory wheeze noted.
O2 sat: 89% on room air → improved to 95% on 2L NC.

LABS/IMAGING:
CXR: Bilateral infiltrates consistent with pneumonia.
CRP: 45 mg/L. Procalcitonin: 0.8 ng/mL. WBC: 15.4 k/uL.

ASSESSMENT:
1. Community-acquired pneumonia — started azithromycin + ceftriaxone
2. COPD exacerbation — oral prednisone 40mg x5 days, bronchodilators
3. Hypoxemia — supplemental O2, monitor

Patient will be admitted for observation. Pulmonology consulted.
""",

    "Metabolic — Endocrine Note": """
ENDOCRINOLOGY CLINIC NOTE
Date: 02/28/2025

45-year-old male referred for uncontrolled diabetes mellitus type 2 and obesity.

HISTORY: Patient reports fatigue, polyuria, and polydipsia x 3 months. 
No blurry vision. No foot ulcers. Denies hypoglycemic episodes.
Diet has been poor — high sugar intake. Exercise: none.

PMH: Hypothyroidism on levothyroxine 100mcg, gout on allopurinol, 
hypertension on amlodipine.

VITALS: Weight: 118 kg, BMI: 38.2 kg/m², BP: 144/88 mmHg

LABS:
HbA1c: 11.4% (severely elevated), Fasting glucose: 318 mg/dL
TSH: 3.2 mIU/L (therapeutic), LDL: 142 mg/dL, Triglycerides: 310 mg/dL
Uric acid: 7.8 mg/dL, Creatinine: 0.9 mg/dL, eGFR: >90

PLAN:
1. Type 2 DM — add semaglutide 0.5mg weekly SC (GLP-1 agonist for weight control)
2. Initiate insulin glargine 20 units at bedtime, titrate to fasting glucose <130
3. Hypertriglyceridemia — add fenofibrate 145mg daily
4. Obesity — dietary counseling, weight management program referral
5. Repeat HbA1c in 3 months
"""
}


@st.cache_resource
def load_pipeline():
    """Load all pipeline components (cached)."""
    components = {}
    with st.spinner("Loading NLP pipeline..."):
        try:
            from src.pipeline.deidentify import DeIdentifier
            components["deidentifier"] = DeIdentifier()
        except Exception as e:
            components["deidentifier"] = None

        try:
            from src.pipeline.preprocess import ClinicalPreprocessor
            components["preprocessor"] = ClinicalPreprocessor()
        except Exception:
            components["preprocessor"] = None

        try:
            from src.ner.extractor import ClinicalNERExtractor
            components["ner"] = ClinicalNERExtractor()
        except Exception:
            components["ner"] = None

        try:
            from src.ner.negation import NegExDetector
            components["negex"] = NegExDetector()
        except Exception:
            components["negex"] = None

        try:
            from src.ner.umls_mapper import UMLSMapper
            components["umls"] = UMLSMapper()
        except Exception:
            components["umls"] = None

        try:
            from src.classifier.model import NoteClassifier
            components["classifier"] = NoteClassifier()
        except Exception:
            components["classifier"] = None

    return components


def render():
    """Render the Analyze Note page."""
    st.markdown("## 🔬 Clinical Note Analyzer")
    st.markdown('<p style="color:#94a3b8;margin-top:-8px;">De-identify · Extract Entities · Classify · Map to UMLS</p>', unsafe_allow_html=True)
    st.markdown("---")

    # Load pipeline
    pipeline = load_pipeline()

    # ── Input Section ──────────────────────────────────────────────────────────
    col_input, col_options = st.columns([3, 1])

    with col_options:
        st.markdown('<div class="section-header">⚙️ Options</div>', unsafe_allow_html=True)
        sample = st.selectbox("Load sample note:", ["(Paste your own)"] + list(SAMPLE_NOTES.keys()))
        apply_deid = st.checkbox("Apply De-identification", value=True)
        show_negated = st.checkbox("Show negated entities", value=True)
        st.markdown("<br>", unsafe_allow_html=True)
        note_type = st.selectbox("Note type:", [
            "discharge", "physician", "radiology", "operative", "pathology", "nursing", "unknown"
        ])

    with col_input:
        st.markdown('<div class="section-header">📄 Clinical Note Input</div>', unsafe_allow_html=True)
        default_text = SAMPLE_NOTES.get(sample, "") if sample != "(Paste your own)" else ""
        note_text = st.text_area(
            "Paste or type clinical note text:",
            value=default_text.strip(),
            height=320,
            placeholder="Patient is a 58-year-old male with hypertension and diabetes presenting with chest pain...",
            label_visibility="collapsed",
        )

    run_btn = st.button("🚀 Analyze Note", use_container_width=True)

    if not run_btn or not note_text.strip():
        if not run_btn:
            _render_welcome()
        else:
            st.warning("Please enter or select a clinical note to analyze.")
        return

    # ── Run Pipeline ───────────────────────────────────────────────────────────
    with st.spinner("Running ClinicalLens pipeline..."):
        t_start = time.time()

        # Step 1: De-identification
        deid_text = note_text
        phi_count = 0
        if apply_deid and pipeline.get("deidentifier"):
            deid_result = pipeline["deidentifier"].deidentify(note_text)
            deid_text = deid_result.deidentified_text
            phi_count = deid_result.phi_count

        # Step 2: Preprocess
        working_text = deid_text
        if pipeline.get("preprocessor"):
            processed = pipeline["preprocessor"].preprocess(deid_text)
            working_text = processed.cleaned_text

        # Step 3: NER
        entities = []
        if pipeline.get("ner"):
            entities = pipeline["ner"].extract(working_text)

        # Step 4: Negation
        if pipeline.get("negex") and entities:
            pipeline["negex"].detect_all(working_text, entities)

        # Step 5: UMLS mapping
        if pipeline.get("umls") and entities:
            pipeline["umls"].map_entities(entities)

        # Step 6: Classification
        cls_result = None
        if pipeline.get("classifier"):
            cls_result = pipeline["classifier"].classify(working_text, note_type)

        elapsed = time.time() - t_start

    # ── Results ────────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("## 📊 Analysis Results")

    # KPI cards
    negated_count = sum(1 for e in entities if e.negated)
    affirmed_count = len(entities) - negated_count
    confidence_pct = f"{cls_result.confidence * 100:.1f}%" if cls_result else "N/A"

    kpi_cols = st.columns(5)
    kpis = [
        ("🔒 PHI Redacted", str(phi_count)),
        ("🧬 Entities Found", str(len(entities))),
        ("✅ Affirmed", str(affirmed_count)),
        ("🚫 Negated", str(negated_count)),
        ("⚡ Time (ms)", f"{elapsed*1000:.0f}"),
    ]
    for col, (label, val) in zip(kpi_cols, kpis):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{val}</div>
                <div class="metric-label">{label}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Classification result
    if cls_result:
        cls_col, conf_col = st.columns([2, 1])
        with cls_col:
            st.markdown('<div class="section-header">🏷️ Classification</div>', unsafe_allow_html=True)
            st.markdown(f"""
            <div style="padding:16px; background:rgba(99,102,241,0.08); border-radius:12px; border:1px solid rgba(99,102,241,0.2);">
                <div style="margin-bottom:8px;">
                    <span class="icd-badge">ICD-10: {cls_result.icd10_chapter}</span>
                    <span style="color:#e2e8f0;font-size:1rem;font-weight:600;margin-left:12px;">{cls_result.icd10_name}</span>
                </div>
                <div style="color:#a78bfa;font-size:0.9rem;font-weight:500;">
                    🔬 Phenotype: <b style="color:#c4b5fd;">{cls_result.phenotype}</b>
                </div>
                <div style="color:#64748b;font-size:0.75rem;margin-top:6px;">Model: {cls_result.model_used}</div>
            </div>
            """, unsafe_allow_html=True)

        with conf_col:
            st.markdown('<div class="section-header">📈 Confidence</div>', unsafe_allow_html=True)
            conf_val = cls_result.confidence
            st.markdown(f"""
            <div style="padding:16px; background:rgba(99,102,241,0.08); border-radius:12px; border:1px solid rgba(99,102,241,0.2);">
                <div style="font-size:2rem;font-weight:800;background:linear-gradient(135deg,#6366f1,#a855f7);
                     -webkit-background-clip:text;-webkit-text-fill-color:transparent;">
                    {conf_val*100:.1f}%
                </div>
                <div class="confidence-bg" style="margin-top:8px;">
                    <div class="confidence-bar" style="width:{conf_val*100:.0f}%;"></div>
                </div>
                <div style="color:#64748b;font-size:0.75rem;margin-top:6px;">
                    {'🟢 High confidence' if conf_val > 0.7 else '🟡 Medium confidence' if conf_val > 0.4 else '🔴 Low confidence — review recommended'}
                </div>
            </div>
            """, unsafe_allow_html=True)

        # Top predictions
        with st.expander("🔢 Top-5 Predictions"):
            for pred in cls_result.top_predictions[:5]:
                rank = pred.get("rank", "")
                chapter = pred.get("chapter", "")
                score = pred.get("score", 0)
                bar_w = int(score * 300)
                st.markdown(f"""
                <div style="display:flex;align-items:center;margin:6px 0;gap:12px;">
                    <span style="color:#6366f1;font-weight:700;min-width:20px;">#{rank}</span>
                    <span style="color:#e2e8f0;min-width:240px;font-size:0.85rem;">{chapter}</span>
                    <div style="height:6px;width:{bar_w}px;background:linear-gradient(90deg,#6366f1,#a855f7);border-radius:3px;"></div>
                    <span style="color:#94a3b8;font-size:0.8rem;">{score:.3f}</span>
                </div>
                """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Entity extraction view
    left, right = st.columns([2, 1])

    with left:
        st.markdown('<div class="section-header">🧬 Entity Extraction</div>', unsafe_allow_html=True)
        if entities:
            highlighted_html = entity_highlighter.highlight_entities(
                working_text, entities, show_negated=show_negated
            )
            st.markdown(f"""
            <div style="background:rgba(255,255,255,0.03);border:1px solid rgba(99,102,241,0.15);
                        border-radius:12px;padding:20px;max-height:400px;overflow-y:auto;
                        font-size:0.88rem;line-height:1.8;color:#cbd5e1;">
                {highlighted_html}
            </div>
            """, unsafe_allow_html=True)
        else:
            st.info("No entities extracted.")

    with right:
        st.markdown('<div class="section-header">📋 Entity Summary</div>', unsafe_allow_html=True)
        if entities:
            from collections import Counter
            label_counts = Counter(
                ("NEGATED" if e.negated else e.label) for e in entities
            )
            colors = {
                "CONDITION": "#ef4444", "SYMPTOM": "#f97316", "MEDICATION": "#3b82f6",
                "PROCEDURE": "#8b5cf6", "LAB_VALUE": "#10b981", "ANATOMY": "#f59e0b",
                "NEGATED": "#6b7280",
            }
            for label, count in sorted(label_counts.items(), key=lambda x: x[1], reverse=True):
                color = colors.get(label, "#6366f1")
                bar_w = min(int(count / max(label_counts.values()) * 100), 100)
                st.markdown(f"""
                <div style="margin:8px 0;">
                    <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
                        <span style="color:{color};font-weight:600;font-size:0.82rem;">{label}</span>
                        <span style="color:#94a3b8;font-size:0.82rem;">{count}</span>
                    </div>
                    <div style="height:6px;background:rgba(255,255,255,0.05);border-radius:3px;overflow:hidden;">
                        <div style="height:100%;width:{bar_w}%;background:{color};border-radius:3px;opacity:0.8;"></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

        # UMLS-mapped entities table
        mapped = [e for e in entities if e.umls_id and not e.negated]
        if mapped:
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<div class="section-header">🔗 UMLS Mappings</div>', unsafe_allow_html=True)
            for e in mapped[:8]:
                st.markdown(f"""
                <div style="padding:8px;margin:4px 0;background:rgba(255,255,255,0.03);
                            border-radius:8px;border-left:3px solid {colors.get(e.label,'#6366f1')};">
                    <div style="font-size:0.82rem;color:#e2e8f0;font-weight:600;">{e.text}</div>
                    <div style="font-size:0.72rem;color:#64748b;">CUI: {e.umls_id} · {e.umls_name or '—'}</div>
                    {f'<div style="font-size:0.72rem;color:#6366f1;">ICD-10: {e.icd10_code}</div>' if e.icd10_code else ''}
                </div>
                """, unsafe_allow_html=True)

    # De-identified text
    if apply_deid and phi_count > 0:
        with st.expander(f"🔒 De-identified Text ({phi_count} PHI items redacted)"):
            st.markdown(f"""
            <div style="background:rgba(255,255,255,0.03);border:1px solid rgba(99,102,241,0.15);
                        border-radius:12px;padding:20px;max-height:300px;overflow-y:auto;
                        font-size:0.85rem;line-height:1.7;color:#94a3b8;white-space:pre-wrap;">
{deid_text}
            </div>
            """, unsafe_allow_html=True)


def _render_welcome():
    """Welcome screen when no note is input."""
    st.markdown("""
    <div style="text-align:center;padding:60px 20px;">
        <div style="font-size:4rem;margin-bottom:16px;">🏥</div>
        <h2 style="color:#e2e8f0;font-weight:700;">Welcome to ClinicalLens</h2>
        <p style="color:#64748b;max-width:500px;margin:0 auto 32px;">
            Paste a clinical note above or load a sample note, then click <b style="color:#6366f1;">Analyze Note</b> 
            to run the full NLP pipeline.
        </p>
        <div style="display:flex;gap:16px;justify-content:center;flex-wrap:wrap;">
            <div style="padding:16px 24px;background:rgba(99,102,241,0.08);border:1px solid rgba(99,102,241,0.2);border-radius:12px;max-width:180px;">
                <div style="font-size:1.5rem;">🔒</div>
                <div style="color:#e2e8f0;font-weight:600;font-size:0.9rem;margin-top:8px;">De-identification</div>
                <div style="color:#64748b;font-size:0.75rem;">HIPAA-compliant PHI scrubbing</div>
            </div>
            <div style="padding:16px 24px;background:rgba(99,102,241,0.08);border:1px solid rgba(99,102,241,0.2);border-radius:12px;max-width:180px;">
                <div style="font-size:1.5rem;">🧬</div>
                <div style="color:#e2e8f0;font-weight:600;font-size:0.9rem;margin-top:8px;">Clinical NER</div>
                <div style="color:#64748b;font-size:0.75rem;">6 entity types + negation</div>
            </div>
            <div style="padding:16px 24px;background:rgba(99,102,241,0.08);border:1px solid rgba(99,102,241,0.2);border-radius:12px;max-width:180px;">
                <div style="font-size:1.5rem;">🏷️</div>
                <div style="color:#e2e8f0;font-weight:600;font-size:0.9rem;margin-top:8px;">ICD-10 Classifier</div>
                <div style="color:#64748b;font-size:0.75rem;">20 chapter phenotype labels</div>
            </div>
            <div style="padding:16px 24px;background:rgba(99,102,241,0.08);border:1px solid rgba(99,102,241,0.2);border-radius:12px;max-width:180px;">
                <div style="font-size:1.5rem;">🔗</div>
                <div style="color:#e2e8f0;font-weight:600;font-size:0.9rem;margin-top:8px;">UMLS Mapping</div>
                <div style="color:#64748b;font-size:0.75rem;">SNOMED-CT / ICD-10 normalization</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
