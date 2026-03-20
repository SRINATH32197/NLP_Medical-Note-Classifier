# ClinicalLens 🏥
### A Clinical Note NLP Classifier for Phenotype & Diagnostic Correlation

ClinicalLens is an end-to-end NLP pipeline for analyzing unstructured EHR clinical notes. Inspired by Vanderbilt University research, it extracts structured medical knowledge, classifies notes by ICD-10 chapters/phenotypes, and discovers meaningful diagnostic correlations through a phenotype knowledge graph.

![ClinicalLens Demo](https://img.shields.io/badge/Status-Project_Prototype-blue) 
![NLP](https://img.shields.io/badge/NLP-BioBERT%20%2F%20ClinicalBERT-green)
![Graph](https://img.shields.io/badge/Graph-Neo4j%20%2F%20NetworkX-orange)

## 🚀 Features

*   **🔒 De-identification**: HIPAA-compliant PHI scrubbing using Microsoft Presidio and clinical regex patterns (all 18 identifiers).
*   **🧬 Named Entity Recognition (NER)**: Extract conditions, symptoms, medications, procedures, lab values, and anatomy using BioBERT/ClinicalBERT.
*   **🚫 Negation Detection**: NegEx-based detection of negated conditions (e.g., "denies chest pain").
*   **🏷️ Note Classification**: Fine-tuned RoBERTa/BERT for mapping notes to major ICD-10 chapters and clinical phenotypes.
*   **🔗 UMLS/SNOMED Normalization**: Map extracted terms to standard Concept Unique Identifiers (CUIs).
*   **🕸️ Phenotype Correlation Engine**: Discover comorbidities and diagnostic patterns using PPG (Phenotype Phenotype Graphs).
*   **🔍 Semantic Search**: Domain-specific vector search using MedCPT/BioLORD embeddings and ChromaDB.
*   **📊 Streamlit Dashboard**: Rich, premium interface for analysis, visualization, and search.

## 📁 Project Structure

```text
NLP_Medical Note Classifier/
├── src/
│   ├── pipeline/      # De-identification & Preprocessing
│   ├── ner/           # NER (BioBERT) & Negation Detection
│   ├── classifier/    # ICD-10 Chapter Classification
│   ├── knowledge_graph/ # Neo4j Graph & Phenotype Correlation
│   ├── vector_store/  # Semantic Search / ChromaDB
│   └── api/           # FastAPI Backend
├── dashboard/         # Streamlit Frontend
├── notebooks/         # training and evaluation
├── scripts/           # Data generation utilities
├── configs/           # Centralized configuration
└── README.md
```

## 🛠️ Setup & Installation

### 1. Environment
```bash
python -m venv venv
source venv/bin/activate  # venv\Scripts\activate on Windows
pip install -r requirements.txt
```

### 2. Models
Download the SciSpacy model:
```bash
pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_core_sci_sm-0.5.4.tar.gz
```

### 3. Run Application
Run the FastAPI backend:
```bash
python src/api/main.py
```

Run the Streamlit dashboard:
```bash
streamlit run dashboard/app.py
```

## 🧪 Evaluation Metrics
ClinicalLens is evaluated on clinical NLP standards:
*   **NER**: F1-score (span-level), Precision, Recall.
*   **Classification**: Macro-F1, AUC-ROC, Cohen's Kappa.
*   **Negation**: NegEx accuracy on clinical datasets.

## ⚖️ Ethics & Compliance
*   **PHI Handling**: All notes undergo de-identification before analysis.
*   **Disclaimer**: This system is a research prototype and is not a clinical decision support tool.
*   **Bias Analysis**: Future work includes auditing performance across demographic groups.

## 🎓 Acknowledgments
*   Datasets: Synthea, MTSamples, i2b2/n2c2 challenges.
*   Frameworks: HuggingFace Transformers, SciSpacy, Presidio, FastAPI, Streamlit.
