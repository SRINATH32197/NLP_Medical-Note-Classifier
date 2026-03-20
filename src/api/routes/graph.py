"""
ClinicalLens — Knowledge Graph API Routes
GET /api/v1/graph/data — Get graph data for visualization
GET /api/v1/graph/cooccurrences/{condition} — Get co-occurring conditions
GET /api/v1/graph/matrix — Get co-occurrence matrix for heatmap
GET /api/v1/graph/correlations — Get top phenotype correlations
"""
from __future__ import annotations
from loguru import logger
from fastapi import APIRouter, HTTPException, Depends, Query

router = APIRouter()


def get_app_state():
    from src.api.main import app_state
    return app_state


@router.get("/graph/data", summary="Get full graph data for visualization")
async def get_graph_data(
    max_nodes: int = Query(default=80, ge=10, le=200),
    state=Depends(get_app_state),
):
    """Return nodes and edges for co-occurrence graph visualization."""
    if not state.kg_builder:
        raise HTTPException(status_code=503, detail="Knowledge graph not available.")
    try:
        return state.kg_builder.get_graph_data(max_nodes=max_nodes)
    except Exception as e:
        logger.error(f"Graph data error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/graph/cooccurrences/{condition_id}",
            summary="Get conditions co-occurring with a given condition")
async def get_cooccurrences(
    condition_id: str,
    top_k: int = Query(default=10, ge=1, le=50),
    state=Depends(get_app_state),
):
    """Return top co-occurring conditions for a given condition ID."""
    if not state.kg_builder:
        raise HTTPException(status_code=503, detail="Knowledge graph not available.")
    try:
        return state.kg_builder.get_cooccurrences(condition_id, top_k=top_k)
    except Exception as e:
        logger.error(f"Cooccurrence error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/graph/matrix", summary="Get co-occurrence matrix for heatmap")
async def get_matrix(
    top_n: int = Query(default=15, ge=5, le=30),
    state=Depends(get_app_state),
):
    """Return co-occurrence matrix data for heatmap visualization."""
    if not state.kg_builder:
        raise HTTPException(status_code=503, detail="Knowledge graph not available.")
    try:
        labels, matrix = state.kg_builder.get_cooccurrence_matrix(top_n=top_n)
        return {"labels": labels, "matrix": matrix}
    except Exception as e:
        logger.error(f"Matrix error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/graph/correlations", summary="Get top phenotype correlations")
async def get_correlations(
    top_n: int = Query(default=20, ge=5, le=100),
    state=Depends(get_app_state),
):
    """Return top phenotype co-occurrence pairs ranked by NPMI."""
    if not state.correlator:
        raise HTTPException(status_code=503, detail="Correlator not available.")
    try:
        top = state.correlator.get_top_cooccurrences(top_n=top_n)
        return [
            {
                "condition_a": c.condition_a,
                "condition_b": c.condition_b,
                "co_count": c.co_count,
                "pmi": c.pmi,
                "npmi": c.npmi,
                "jaccard": c.jaccard,
                "lift": c.lift,
            }
            for c in top
        ]
    except Exception as e:
        logger.error(f"Correlation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
