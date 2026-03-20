"""
ClinicalLens — NegEx Negation Detection
Detects negated medical entities using a sliding-window NegEx algorithm.
E.g., "no fever", "denies chest pain", "negative for pneumonia" → negated=True
"""
import re
from dataclasses import dataclass
from loguru import logger

from src.ner.extractor import Entity


# ─── Negation trigger terms ─────────────────────────────────────────────────────
PRE_NEGATIONS = [
    "no", "not", "without", "denies", "denied", "denying", "absence of",
    "absent", "negative for", "never", "no evidence of", "no sign of",
    "no signs of", "no history of", "rules out", "ruled out", "rule out",
    "absence", "lack of", "lacking", "free of", "free from", "cannot",
    "can't", "couldn't", "didn't", "does not", "don't", "doubt",
    "failed to", "free", "negative", "non", "nor", "not demonstrate",
    "nothing", "nowhere", "unlikely", "unremarkable for", "was not",
    "were not", "without evidence of", "without signs of",
]

POST_NEGATIONS = [
    "was ruled out", "is ruled out", "are ruled out", "were ruled out",
    "has been ruled out", "have been ruled out", "is absent",
    "is not present", "are not present", "was not found",
    "were not found", "is not detected", "are not detected",
    "not identified", "not seen", "not visualized", "not appreciated",
    "is denied", "are denied", "is negative", "are negative",
]

# Pseudo-negations (should NOT trigger negation)
PSEUDO_NEGATIONS = [
    "not only", "not just", "not sure", "not certain", "not clear",
    "no increase", "no change", "no improvement", "no worsening",
    "no progression", "no further", "no new", "not new",
]

# Conjunction terms (negation terminators)
CONJUNCTION_TERMS = [
    "but", "however", "although", "nevertheless", "except", "apart from",
    "aside from", "other than", "otherwise", "though", "yet", "still",
    "despite", "in spite of", "whereas",
]


@dataclass
class NegationResult:
    """Result of negation detection for a single entity."""
    entity: Entity
    is_negated: bool
    trigger: str = ""
    trigger_position: str = ""  # "pre" | "post"
    confidence: float = 1.0


class NegExDetector:
    """
    NegEx negation detection algorithm.
    Uses a sliding window of N tokens before/after an entity span
    to detect pre- and post-negation triggers.
    """

    def __init__(self, window_size: int = 6):
        self.window_size = window_size
        self._compile_patterns()

    def _compile_patterns(self):
        """Pre-compile regex patterns for performance."""
        def _make_pattern(terms: list[str]) -> re.Pattern:
            sorted_terms = sorted(terms, key=len, reverse=True)  # longest first
            escaped = [re.escape(t) for t in sorted_terms]
            return re.compile(r"\b(" + "|".join(escaped) + r")\b", re.IGNORECASE)

        self.pre_pattern = _make_pattern(PRE_NEGATIONS)
        self.post_pattern = _make_pattern(POST_NEGATIONS)
        self.pseudo_pattern = _make_pattern(PSEUDO_NEGATIONS)
        self.conjunction_pattern = _make_pattern(CONJUNCTION_TERMS)

    def detect(self, text: str, entity: Entity) -> NegationResult:
        """
        Detect if a specific entity is negated in the text.

        Strategy:
        1. Extract pre-window (tokens before entity start)
        2. Extract post-window (tokens after entity end)
        3. Check for negation triggers in both windows
        4. Guard against pseudo-negations and conjunctions
        """
        text_lower = text.lower()
        entity_start = entity.start
        entity_end = entity.end

        # ── Pre-negation window ────────────────────────────────────────────────
        pre_text = text[:entity_start]
        pre_words = pre_text.split()
        pre_window = " ".join(pre_words[-self.window_size:])
        pre_window_lower = pre_window.lower()

        # ── Post-negation window ───────────────────────────────────────────────
        post_text = text[entity_end:]
        post_words = post_text.split()
        post_window = " ".join(post_words[:self.window_size])
        post_window_lower = post_window.lower()

        # ── Guard: Check for pseudo-negations ──────────────────────────────────
        full_window = pre_window + " " + post_window
        if self.pseudo_pattern.search(full_window):
            return NegationResult(entity=entity, is_negated=False,
                                  trigger="pseudo-negation detected")

        # ── Check pre-window ──────────────────────────────────────────────────
        # Terminate search at conjunction terms
        conj_match = self.conjunction_pattern.search(pre_window_lower)
        effective_pre = pre_window_lower
        if conj_match:
            effective_pre = pre_window_lower[conj_match.end():]

        neg_match = self.pre_pattern.search(effective_pre)
        if neg_match:
            trigger = neg_match.group()
            # Verify no conjunction between trigger and entity
            between = effective_pre[neg_match.end():]
            if not self.conjunction_pattern.search(between):
                return NegationResult(
                    entity=entity,
                    is_negated=True,
                    trigger=trigger,
                    trigger_position="pre",
                    confidence=0.95,
                )

        # ── Check post-window ─────────────────────────────────────────────────
        conj_post = self.conjunction_pattern.search(post_window_lower)
        effective_post = post_window_lower
        if conj_post:
            effective_post = post_window_lower[:conj_post.start()]

        post_match = self.post_pattern.search(effective_post)
        if post_match:
            return NegationResult(
                entity=entity,
                is_negated=True,
                trigger=post_match.group(),
                trigger_position="post",
                confidence=0.90,
            )

        return NegationResult(entity=entity, is_negated=False)

    def detect_all(self, text: str, entities: list[Entity]) -> list[NegationResult]:
        """Detect negation for a list of entities in a text."""
        results = []
        for entity in entities:
            result = self.detect(text, entity)
            # Update the entity's negated flag
            entity.negated = result.is_negated
            results.append(result)
        return results

    def filter_affirmed(self, entities: list[Entity]) -> list[Entity]:
        """Return only non-negated (affirmed) entities."""
        return [e for e in entities if not e.negated]

    def summary(self, results: list[NegationResult]) -> dict:
        """Summarize negation detection results."""
        total = len(results)
        negated = sum(1 for r in results if r.is_negated)
        return {
            "total_entities": total,
            "negated": negated,
            "affirmed": total - negated,
            "negation_rate": round(negated / total, 3) if total > 0 else 0.0,
        }
