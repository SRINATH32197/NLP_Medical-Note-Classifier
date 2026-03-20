"""
ClinicalLens — FastAPI Backend
Main application entry point with all route registrations.
"""
from __future__ import annotations
import os
from contextlib import asynccontextmanager
from loguru import logger

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Load env
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ─── App metadata ────────────────────────────────────────────────────────────────
APP_TITLE = "ClinicalLens API"
APP_DESCRIPTION = """
## ClinicalLens — Clinical Note NLP Classifier

A powerful API for:
- **De-identification** of PHI from clinical notes
- **Named Entity Recognition** (conditions, symptoms, medications)
- **Note Classification** into ICD-10 chapters and phenotypes
- **Semantic Search** over historical clinical notes
- **Phenotype Co-occurrence** graph and correlation analysis
"""
APP_VERSION = "0.1.0"


# ─── Shared state (loaded on startup) ──────────────────────────────────────────
class AppState:
    deidentifier = None
    preprocessor = None
    ner_extractor = None
    negex_detector = None
    umls_mapper = None
    classifier = None
    vector_store = None
    kg_builder = None
    correlator = None


app_state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown lifecycle."""
    logger.info("Starting ClinicalLens API...")

    # ── Load all ML components ────────────────────────────────────────────────
    try:
        from src.pipeline.deidentify import DeIdentifier
        app_state.deidentifier = DeIdentifier()
        logger.info("✓ De-identifier loaded")
    except Exception as e:
        logger.warning(f"De-identifier failed: {e}")

    try:
        from src.pipeline.preprocess import ClinicalPreprocessor
        app_state.preprocessor = ClinicalPreprocessor()
        logger.info("✓ Preprocessor loaded")
    except Exception as e:
        logger.warning(f"Preprocessor failed: {e}")

    try:
        from src.ner.extractor import ClinicalNERExtractor
        app_state.ner_extractor = ClinicalNERExtractor()
        logger.info("✓ NER extractor loaded")
    except Exception as e:
        logger.warning(f"NER extractor failed: {e}")

    try:
        from src.ner.negation import NegExDetector
        app_state.negex_detector = NegExDetector()
        logger.info("✓ NegEx detector loaded")
    except Exception as e:
        logger.warning(f"NegEx detector failed: {e}")

    try:
        from src.ner.umls_mapper import UMLSMapper
        app_state.umls_mapper = UMLSMapper()
        logger.info("✓ UMLS mapper loaded")
    except Exception as e:
        logger.warning(f"UMLS mapper failed: {e}")

    try:
        from src.classifier.model import NoteClassifier
        model_path = os.getenv("CLASSIFIER_MODEL_PATH", None)
        app_state.classifier = NoteClassifier(model_path=model_path)
        logger.info("✓ Note classifier loaded")
    except Exception as e:
        logger.warning(f"Note classifier failed: {e}")

    try:
        from src.vector_store.embedder import ClinicalVectorStore
        persist_dir = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
        app_state.vector_store = ClinicalVectorStore(persist_dir=persist_dir)
        logger.info("✓ Vector store loaded")
    except Exception as e:
        logger.warning(f"Vector store failed: {e}")

    try:
        from src.knowledge_graph.graph_builder import KnowledgeGraphBuilder
        app_state.kg_builder = KnowledgeGraphBuilder(
            neo4j_uri=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
            neo4j_user=os.getenv("NEO4J_USER", "neo4j"),
            neo4j_password=os.getenv("NEO4J_PASSWORD", "clinicallens"),
        )
        logger.info("✓ Knowledge graph builder loaded")
    except Exception as e:
        logger.warning(f"Knowledge graph builder failed: {e}")

    try:
        from src.knowledge_graph.correlations import PhenotypeCorrelator
        app_state.correlator = PhenotypeCorrelator()
        logger.info("✓ Phenotype correlator loaded")
    except Exception as e:
        logger.warning(f"Phenotype correlator failed: {e}")

    logger.info("ClinicalLens API started successfully!")
    yield

    # Cleanup
    if app_state.kg_builder:
        app_state.kg_builder.close()
    logger.info("ClinicalLens API shut down.")


# ─── FastAPI App ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title=APP_TITLE,
    description=APP_DESCRIPTION,
    version=APP_VERSION,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ─── CORS ────────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # Restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Routes ──────────────────────────────────────────────────────────────────────
from src.api.routes import classify, search, graph   # noqa: E402

app.include_router(classify.router, prefix="/api/v1", tags=["Classification"])
app.include_router(search.router,   prefix="/api/v1", tags=["Search"])
app.include_router(graph.router,    prefix="/api/v1", tags=["Knowledge Graph"])


# ─── Health / Root ───────────────────────────────────────────────────────────────
@app.get("/", tags=["Health"])
async def root():
    return {
        "service": "ClinicalLens API",
        "version": APP_VERSION,
        "status": "running",
        "docs": "/docs",
    }


@app.get("/health", tags=["Health"])
async def health():
    return {
        "status": "healthy",
        "components": {
            "deidentifier":  app_state.deidentifier is not None,
            "preprocessor":  app_state.preprocessor is not None,
            "ner_extractor": app_state.ner_extractor is not None,
            "classifier":    app_state.classifier is not None,
            "vector_store":  app_state.vector_store is not None,
            "kg_builder":    app_state.kg_builder is not None,
        },
    }


def start():
    """Entry point for CLI."""
    import uvicorn
    uvicorn.run(
        "src.api.main:app",
        host=os.getenv("API_HOST", "0.0.0.0"),
        port=int(os.getenv("API_PORT", 8000)),
        reload=os.getenv("APP_ENV", "development") == "development",
        log_level="info",
    )


if __name__ == "__main__":
    start()
