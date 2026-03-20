"""
ClinicalLens — Vector Store for Semantic Search
Embeds clinical notes using BioLORD/MedCPT and stores in ChromaDB.
"""
from __future__ import annotations
import json
import hashlib
from pathlib import Path
from dataclasses import dataclass
from typing import Optional
from loguru import logger

try:
    import chromadb
    from chromadb.config import Settings
    CHROMA_AVAILABLE = True
except ImportError:
    CHROMA_AVAILABLE = False
    logger.warning("ChromaDB not available.")

try:
    from sentence_transformers import SentenceTransformer
    SBERT_AVAILABLE = True
except ImportError:
    SBERT_AVAILABLE = False
    logger.warning("Sentence-transformers not available. Using TF-IDF search.")

try:
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


@dataclass
class SearchResult:
    """A semantic search result."""
    note_id: str
    text_snippet: str
    score: float
    metadata: dict


class ClinicalVectorStore:
    """
    Semantic search over clinical notes using dense embeddings.
    Primary: ChromaDB + BioLORD sentence embeddings
    Fallback: TF-IDF sparse search
    """

    def __init__(
        self,
        persist_dir: str = "./chroma_db",
        collection_name: str = "clinical_notes",
        embedding_model: str = "FremyCompany/BioLORD-2023",
        use_gpu: bool = False,
    ):
        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name
        self.embedding_model_name = embedding_model
        self.embedder = None
        self.chroma_client = None
        self.collection = None
        self._tfidf_texts = []
        self._tfidf_ids = []
        self._tfidf_vectorizer = None
        self._tfidf_matrix = None

        self._load_embedder(use_gpu)
        self._setup_chroma()

    def _load_embedder(self, use_gpu: bool):
        """Load sentence embedding model."""
        if not SBERT_AVAILABLE:
            logger.warning("Using TF-IDF fallback for search.")
            return

        models_to_try = [
            self.embedding_model_name,
            "sentence-transformers/paraphrase-MiniLM-L6-v2",
            "sentence-transformers/all-MiniLM-L6-v2",
        ]
        for model_name in models_to_try:
            try:
                device = "cuda" if use_gpu else "cpu"
                self.embedder = SentenceTransformer(model_name, device=device)
                logger.info(f"Embedder loaded: {model_name}")
                return
            except Exception as e:
                logger.warning(f"Could not load embedder {model_name}: {e}")

    def _setup_chroma(self):
        """Initialize ChromaDB collection."""
        if not CHROMA_AVAILABLE or not self.embedder:
            logger.info("Using TF-IDF in-memory search.")
            return

        try:
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self.chroma_client = chromadb.PersistentClient(
                path=str(self.persist_dir),
                settings=Settings(anonymized_telemetry=False),
            )
            self.collection = self.chroma_client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info(f"ChromaDB collection '{self.collection_name}' ready. "
                        f"Documents: {self.collection.count()}")
        except Exception as e:
            logger.warning(f"ChromaDB setup failed ({e}). Using TF-IDF.")
            self.chroma_client = None
            self.collection = None

    def embed_text(self, text: str) -> list[float]:
        """Compute embedding for a single text."""
        if not self.embedder:
            return []
        return self.embedder.encode(text[:2000], normalize_embeddings=True).tolist()

    def add_note(
        self,
        note_id: str,
        text: str,
        metadata: dict = None,
    ):
        """Add a single clinical note to the vector store."""
        if not text.strip():
            return

        metadata = metadata or {}
        snippet = text[:500]

        if self.collection:
            try:
                embedding = self.embed_text(text)
                self.collection.upsert(
                    ids=[note_id],
                    embeddings=[embedding],
                    documents=[snippet],
                    metadatas=[{k: str(v) for k, v in metadata.items()}],
                )
                return
            except Exception as e:
                logger.warning(f"ChromaDB upsert failed ({e}). Falling back to TF-IDF.")

        # TF-IDF fallback
        if note_id not in self._tfidf_ids:
            self._tfidf_texts.append(text)
            self._tfidf_ids.append(note_id)
            self._tfidf_matrix = None  # Invalidate cache

    def add_notes_batch(self, notes: list[dict]):
        """
        Add a batch of notes.
        Each note: {note_id, text, metadata}
        """
        if self.collection and self.embedder:
            try:
                ids = [n["note_id"] for n in notes]
                texts = [n["text"][:2000] for n in notes]
                metas = [{k: str(v) for k, v in n.get("metadata", {}).items()} for n in notes]
                snippets = [t[:500] for t in texts]

                embeddings = self.embedder.encode(
                    texts, normalize_embeddings=True, show_progress_bar=True
                ).tolist()

                self.collection.upsert(
                    ids=ids,
                    embeddings=embeddings,
                    documents=snippets,
                    metadatas=metas,
                )
                logger.info(f"Added {len(notes)} notes to ChromaDB.")
                return
            except Exception as e:
                logger.warning(f"Batch upsert failed ({e}).")

        # TF-IDF fallback
        for note in notes:
            nid = note["note_id"]
            if nid not in self._tfidf_ids:
                self._tfidf_texts.append(note["text"])
                self._tfidf_ids.append(nid)
        self._tfidf_matrix = None

    def search(self, query: str, top_k: int = 10) -> list[SearchResult]:
        """Semantic search over stored notes."""
        if not query.strip():
            return []

        if self.collection:
            return self._chroma_search(query, top_k)
        return self._tfidf_search(query, top_k)

    def _chroma_search(self, query: str, top_k: int) -> list[SearchResult]:
        """Search using ChromaDB."""
        try:
            query_embedding = self.embed_text(query)
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=min(top_k, self.collection.count() or 1),
                include=["documents", "metadatas", "distances"],
            )
            search_results = []
            for i, (doc, meta, dist) in enumerate(zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            )):
                score = 1.0 - dist  # Convert distance to similarity
                search_results.append(SearchResult(
                    note_id=results["ids"][0][i],
                    text_snippet=doc,
                    score=round(score, 4),
                    metadata=meta,
                ))
            return sorted(search_results, key=lambda x: x.score, reverse=True)
        except Exception as e:
            logger.error(f"ChromaDB search error: {e}")
            return []

    def _tfidf_search(self, query: str, top_k: int) -> list[SearchResult]:
        """TF-IDF based search fallback."""
        if not self._tfidf_texts or not SKLEARN_AVAILABLE:
            return []

        if self._tfidf_matrix is None or self._tfidf_vectorizer is None:
            self._tfidf_vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
            self._tfidf_matrix = self._tfidf_vectorizer.fit_transform(self._tfidf_texts)

        query_vec = self._tfidf_vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self._tfidf_matrix)[0]
        top_indices = scores.argsort()[::-1][:top_k]

        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append(SearchResult(
                    note_id=self._tfidf_ids[idx],
                    text_snippet=self._tfidf_texts[idx][:300],
                    score=round(float(scores[idx]), 4),
                    metadata={},
                ))
        return results

    def count(self) -> int:
        """Number of stored notes."""
        if self.collection:
            return self.collection.count()
        return len(self._tfidf_ids)
