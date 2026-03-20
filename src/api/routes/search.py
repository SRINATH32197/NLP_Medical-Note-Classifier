"""
ClinicalLens — Search API Routes
POST /api/v1/search — Semantic search over indexed notes
"""
from __future__ import annotations
from loguru import logger
from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel, Field

router = APIRouter()


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=1000,
                       description="Natural language search query")
    top_k: int = Field(default=10, ge=1, le=50, description="Number of results to return")
    filter_phenotype: str = Field(default=None, description="Filter by phenotype label")


class SearchResultResponse(BaseModel):
    note_id: str
    text_snippet: str
    score: float
    metadata: dict


def get_app_state():
    from src.api.main import app_state
    return app_state


@router.post("/search", response_model=list[SearchResultResponse],
             summary="Semantic search over indexed clinical notes")
async def search_notes(request: SearchRequest, state=Depends(get_app_state)):
    """
    Search over previously analyzed clinical notes using dense vector embeddings.
    Returns the most semantically similar notes to the query.
    """
    if not state.vector_store:
        raise HTTPException(status_code=503, detail="Vector store not available.")

    if state.vector_store.count() == 0:
        return []

    try:
        results = state.vector_store.search(request.query, top_k=request.top_k)

        # Optional phenotype filter
        if request.filter_phenotype:
            results = [
                r for r in results
                if r.metadata.get("phenotype", "").lower() == request.filter_phenotype.lower()
            ]

        return [
            SearchResultResponse(
                note_id=r.note_id,
                text_snippet=r.text_snippet,
                score=r.score,
                metadata=r.metadata,
            )
            for r in results
        ]
    except Exception as e:
        logger.error(f"Search error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/search/stats", summary="Vector store statistics")
async def search_stats(state=Depends(get_app_state)):
    """Return stats about the vector store index."""
    if not state.vector_store:
        raise HTTPException(status_code=503, detail="Vector store not available.")
    return {
        "indexed_notes": state.vector_store.count(),
        "backend": "chromadb" if state.vector_store.collection else "tfidf",
        "embedding_model": state.vector_store.embedding_model_name,
    }
