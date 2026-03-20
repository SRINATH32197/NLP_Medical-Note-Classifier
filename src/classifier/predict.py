"""
ClinicalLens — Classifier Inference
Batch prediction with calibrated confidence scoring.
"""
from __future__ import annotations
from pathlib import Path
from loguru import logger
from src.classifier.model import NoteClassifier, ClassificationResult


class ClinicalPredictor:
    """
    High-throughput inference wrapper for the note classifier.
    Handles batching, caching, and confidence calibration.
    """

    def __init__(
        self,
        model_path: str = None,
        model_name: str = "emilyalsentzer/Bio_ClinicalBERT",
        batch_size: int = 16,
        confidence_threshold: float = 0.5,
    ):
        self.batch_size = batch_size
        self.confidence_threshold = confidence_threshold
        self._cache: dict[str, ClassificationResult] = {}

        self.classifier = NoteClassifier(
            model_name=model_name,
            model_path=model_path,
            confidence_threshold=confidence_threshold,
        )
        logger.info("ClinicalPredictor initialized.")

    def predict(self, text: str, note_id: str = "note", use_cache: bool = True) -> ClassificationResult:
        """Single note prediction with optional caching."""
        cache_key = f"{note_id}:{hash(text)}"
        if use_cache and cache_key in self._cache:
            return self._cache[cache_key]

        result = self.classifier.classify(text, note_id)

        # Flag low-confidence for active learning review
        result.metadata = getattr(result, "metadata", {})
        result.needs_review = result.confidence < self.confidence_threshold

        if use_cache:
            self._cache[cache_key] = result

        return result

    def predict_batch(self, texts: list[str], note_ids: list[str] = None) -> list[ClassificationResult]:
        """Batch prediction."""
        if note_ids is None:
            note_ids = [f"note_{i:05d}" for i in range(len(texts))]

        results = []
        for i in range(0, len(texts), self.batch_size):
            batch_texts = texts[i:i + self.batch_size]
            batch_ids = note_ids[i:i + self.batch_size]
            for text, note_id in zip(batch_texts, batch_ids):
                results.append(self.predict(text, note_id))

        low_conf = sum(1 for r in results if r.confidence < self.confidence_threshold)
        logger.info(f"Batch prediction: {len(results)} notes, {low_conf} low-confidence (need review)")
        return results

    def flag_for_review(self, results: list[ClassificationResult]) -> list[ClassificationResult]:
        """Return results below confidence threshold (for active learning)."""
        return [r for r in results if r.confidence < self.confidence_threshold]
