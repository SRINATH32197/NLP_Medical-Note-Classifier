"""
ClinicalLens — Phenotype Co-occurrence Analysis
Computes statistical co-occurrence metrics from knowledge graph.
"""
from __future__ import annotations
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from loguru import logger


@dataclass
class CooccurrenceMetrics:
    """Statistical metrics for a condition pair."""
    condition_a: str
    condition_b: str
    co_count: int
    count_a: int
    count_b: int
    total_notes: int
    pmi: float      # Pointwise Mutual Information
    npmi: float     # Normalized PMI
    jaccard: float  # Jaccard similarity
    lift: float     # Lift score


class PhenotypeCorrelator:
    """
    Computes phenotype co-occurrence statistics from a corpus of classified notes.
    Uses PMI, NPMI, Jaccard, and Lift for association strength measurement.
    """

    def __init__(self, min_cooccurrence: int = 2):
        self.min_cooccurrence = min_cooccurrence
        self.condition_counts: Counter = Counter()
        self.cooccurrence_counts: Counter = Counter()
        self.total_notes = 0

    def fit(self, notes_conditions: list[list[str]]):
        """
        Fit the correlator on a list of note-level condition sets.
        
        Args:
            notes_conditions: list of lists, each inner list is conditions in one note.
        """
        import itertools

        self.total_notes = len(notes_conditions)
        self.condition_counts.clear()
        self.cooccurrence_counts.clear()

        for conditions in notes_conditions:
            unique_conditions = list(set(conditions))  # Deduplicate within a note
            self.condition_counts.update(unique_conditions)

            for c1, c2 in itertools.combinations(sorted(unique_conditions), 2):
                self.cooccurrence_counts[(c1, c2)] += 1

        logger.info(f"Fitted on {self.total_notes} notes, "
                    f"{len(self.condition_counts)} unique conditions, "
                    f"{len(self.cooccurrence_counts)} co-occurring pairs.")

    def compute_pmi(self, cond_a: str, cond_b: str) -> tuple[float, float]:
        """Compute PMI and NPMI for a condition pair."""
        pair = tuple(sorted([cond_a, cond_b]))
        n = self.total_notes
        if n == 0:
            return 0.0, 0.0

        p_a = self.condition_counts[cond_a] / n
        p_b = self.condition_counts[cond_b] / n
        p_ab = self.cooccurrence_counts[pair] / n

        if p_a == 0 or p_b == 0 or p_ab == 0:
            return -float("inf"), -1.0

        pmi = math.log2(p_ab / (p_a * p_b))
        npmi = pmi / (-math.log2(p_ab))   # Normalize to [-1, 1]
        return round(pmi, 4), round(npmi, 4)

    def compute_jaccard(self, cond_a: str, cond_b: str) -> float:
        """Compute Jaccard similarity for a condition pair."""
        pair = tuple(sorted([cond_a, cond_b]))
        intersection = self.cooccurrence_counts[pair]
        union = (self.condition_counts[cond_a]
                 + self.condition_counts[cond_b]
                 - intersection)
        return round(intersection / union, 4) if union > 0 else 0.0

    def compute_lift(self, cond_a: str, cond_b: str) -> float:
        """Compute lift (association rule mining)."""
        n = self.total_notes
        if n == 0:
            return 0.0
        pair = tuple(sorted([cond_a, cond_b]))
        p_a = self.condition_counts[cond_a] / n
        p_b = self.condition_counts[cond_b] / n
        p_ab = self.cooccurrence_counts[pair] / n
        if p_a * p_b == 0:
            return 0.0
        return round(p_ab / (p_a * p_b), 4)

    def get_top_cooccurrences(self, top_n: int = 50) -> list[CooccurrenceMetrics]:
        """Get top-N co-occurring condition pairs by NPMI."""
        results = []
        for pair, count in self.cooccurrence_counts.items():
            if count < self.min_cooccurrence:
                continue
            cond_a, cond_b = pair
            pmi, npmi = self.compute_pmi(cond_a, cond_b)
            jaccard = self.compute_jaccard(cond_a, cond_b)
            lift = self.compute_lift(cond_a, cond_b)

            results.append(CooccurrenceMetrics(
                condition_a=cond_a,
                condition_b=cond_b,
                co_count=count,
                count_a=self.condition_counts[cond_a],
                count_b=self.condition_counts[cond_b],
                total_notes=self.total_notes,
                pmi=pmi,
                npmi=npmi,
                jaccard=jaccard,
                lift=lift,
            ))

        return sorted(results, key=lambda x: x.npmi, reverse=True)[:top_n]

    def get_condition_profile(self, condition: str) -> dict:
        """Get full co-occurrence profile for a single condition."""
        related = []
        for pair, count in self.cooccurrence_counts.items():
            if condition in pair:
                other = pair[0] if pair[1] == condition else pair[1]
                pmi, npmi = self.compute_pmi(condition, other)
                related.append({
                    "condition": other,
                    "co_count": count,
                    "npmi": npmi,
                    "jaccard": self.compute_jaccard(condition, other),
                    "lift": self.compute_lift(condition, other),
                })

        return {
            "condition": condition,
            "total_notes_with_condition": self.condition_counts[condition],
            "prevalence": round(self.condition_counts[condition] / self.total_notes, 4),
            "co_occurring_conditions": sorted(related, key=lambda x: x["npmi"], reverse=True)[:20],
        }
