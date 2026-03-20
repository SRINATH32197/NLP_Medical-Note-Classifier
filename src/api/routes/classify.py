"""
ClinicalLens — Classification API Routes
POST /api/v1/classify — Classify a single clinical note
POST /api/v1/classify/batch — Classify multiple notes
POST /api/v1/deidentify — De-identify a clinical note
POST /api/v1/analyze — Full pipeline: deidentify → NER → classify
"""
from __future__ import annotations
from typing import Optional
from loguru import logger

from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel, Field

router = APIRouter()


# ─── Request / Response Models ───────────────────────────────────────────────────
class NoteRequest(BaseModel):
    text: str = Field(..., min_length=10, max_length=50000,
                      description="Raw clinical note text")
    note_id: str = Field(default="note_001", description="Unique note identifier")
    note_type: str = Field(default="unknown", description="Note type (discharge, radiology, etc.)")
    deidentify: bool = Field(default=True, description="Apply PHI de-identification")


class BatchNoteRequest(BaseModel):
    notes: list[NoteRequest] = Field(..., max_length=50, description="List of clinical notes")


class EntityResponse(BaseModel):
    text: str
    label: str
    start: int
    end: int
    score: float
    negated: bool
    umls_id: Optional[str]
    umls_name: Optional[str]
    icd10_code: Optional[str]


class ClassificationResponse(BaseModel):
    note_id: str
    icd10_chapter: str
    icd10_name: str
    phenotype: str
    confidence: float
    top_predictions: list[dict]
    model_used: str


class FullAnalysisResponse(BaseModel):
    note_id: str
    deidentified_text: str
    phi_count: int
    entities: list[EntityResponse]
    negated_count: int
    affirmed_count: int
    classification: ClassificationResponse
    processing_time_ms: float


# ─── Dependency: get app_state ────────────────────────────────────────────────────
def get_app_state():
    from src.api.main import app_state
    return app_state


# ─── Endpoints ──────────────────────────────────────────────────────────────────
@router.post("/classify", response_model=ClassificationResponse, summary="Classify a clinical note")
async def classify_note(request: NoteRequest, state=Depends(get_app_state)):
    """Classify a clinical note into ICD-10 chapter and phenotype."""
    if not state.classifier:
        raise HTTPException(status_code=503, detail="Classifier not available.")

    try:
        result = state.classifier.classify(request.text, request.note_id)
        return ClassificationResponse(
            note_id=result.note_id,
            icd10_chapter=result.icd10_chapter,
            icd10_name=result.icd10_name,
            phenotype=result.phenotype,
            confidence=result.confidence,
            top_predictions=result.top_predictions,
            model_used=result.model_used,
        )
    except Exception as e:
        logger.error(f"Classification error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/deidentify", summary="De-identify PHI from a clinical note")
async def deidentify_note(request: NoteRequest, state=Depends(get_app_state)):
    """Apply HIPAA-compliant PHI de-identification."""
    if not state.deidentifier:
        raise HTTPException(status_code=503, detail="De-identifier not available.")

    try:
        result = state.deidentifier.deidentify(request.text)
        return {
            "note_id": request.note_id,
            "deidentified_text": result.deidentified_text,
            "phi_count": result.phi_count,
            "entities_found": result.entities_found[:20],   # Limit response size
            "redaction_rate": result.redaction_rate,
        }
    except Exception as e:
        logger.error(f"De-identification error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/analyze", response_model=FullAnalysisResponse,
             summary="Full pipeline analysis of a clinical note")
async def analyze_note(request: NoteRequest, state=Depends(get_app_state)):
    """
    Run the full ClinicalLens pipeline:
    1. De-identify PHI
    2. Preprocess text
    3. Extract named entities (NER)
    4. Detect negations (NegEx)
    5. Map to UMLS concepts
    6. Classify note (ICD-10 + phenotype)
    7. Index in vector store
    """
    import time
    start_time = time.time()

    try:
        # Step 1: De-identification
        deid_text = request.text
        phi_count = 0
        if request.deidentify and state.deidentifier:
            deid_result = state.deidentifier.deidentify(request.text)
            deid_text = deid_result.deidentified_text
            phi_count = deid_result.phi_count

        # Step 2: Preprocess
        working_text = deid_text
        if state.preprocessor:
            processed = state.preprocessor.preprocess(deid_text, request.note_id)
            working_text = processed.cleaned_text

        # Step 3: NER
        entities = []
        if state.ner_extractor:
            entities = state.ner_extractor.extract(working_text)

        # Step 4: Negation detection
        if state.negex_detector and entities:
            state.negex_detector.detect_all(working_text, entities)

        # Step 5: UMLS mapping
        if state.umls_mapper and entities:
            state.umls_mapper.map_entities(entities)

        # Step 6: Classification
        cls_result = None
        if state.classifier:
            cls_result = state.classifier.classify(working_text, request.note_id)

        # Step 7: Index in vector store
        if state.vector_store:
            metadata = {
                "note_type": request.note_type,
                "icd10_chapter": cls_result.icd10_chapter if cls_result else "",
                "phenotype": cls_result.phenotype if cls_result else "",
            }
            state.vector_store.add_note(request.note_id, working_text, metadata)

        elapsed_ms = round((time.time() - start_time) * 1000, 2)

        # Build entity responses
        entity_responses = [
            EntityResponse(
                text=e.text,
                label=e.label,
                start=e.start,
                end=e.end,
                score=e.score,
                negated=e.negated,
                umls_id=e.umls_id,
                umls_name=e.umls_name,
                icd10_code=e.icd10_code,
            )
            for e in entities
        ]

        negated_count = sum(1 for e in entities if e.negated)
        affirmed_count = len(entities) - negated_count

        cls_response = ClassificationResponse(
            note_id=request.note_id,
            icd10_chapter=cls_result.icd10_chapter if cls_result else "XVIII",
            icd10_name=cls_result.icd10_name if cls_result else "Symptoms and Signs",
            phenotype=cls_result.phenotype if cls_result else "Unspecified",
            confidence=cls_result.confidence if cls_result else 0.0,
            top_predictions=cls_result.top_predictions if cls_result else [],
            model_used=cls_result.model_used if cls_result else "none",
        ) if cls_result else ClassificationResponse(
            note_id=request.note_id,
            icd10_chapter="XVIII", icd10_name="Symptoms and Signs",
            phenotype="Unspecified", confidence=0.0,
            top_predictions=[], model_used="none",
        )

        return FullAnalysisResponse(
            note_id=request.note_id,
            deidentified_text=deid_text,
            phi_count=phi_count,
            entities=entity_responses,
            negated_count=negated_count,
            affirmed_count=affirmed_count,
            classification=cls_response,
            processing_time_ms=elapsed_ms,
        )

    except Exception as e:
        logger.error(f"Full analysis error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
