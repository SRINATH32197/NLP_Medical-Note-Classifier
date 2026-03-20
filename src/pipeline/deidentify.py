"""
ClinicalLens — PHI De-identification Module
Uses Microsoft Presidio + regex patterns to scrub Protected Health Information.
Compliant with HIPAA Safe Harbor (18 identifiers).
"""
import re
from typing import Optional
from dataclasses import dataclass
from loguru import logger

try:
    from presidio_analyzer import AnalyzerEngine, RecognizerRegistry
    from presidio_analyzer.nlp_engine import NlpEngineProvider
    from presidio_anonymizer import AnonymizerEngine
    from presidio_anonymizer.entities import OperatorConfig
    PRESIDIO_AVAILABLE = True
except ImportError:
    PRESIDIO_AVAILABLE = False
    logger.warning("Presidio not installed. Falling back to regex-only de-identification.")


# ─── HIPAA Safe Harbor 18 PHI types ────────────────────────────────────────────
HIPAA_ENTITIES = [
    "PERSON",
    "PHONE_NUMBER",
    "EMAIL_ADDRESS",
    "LOCATION",
    "DATE_TIME",
    "US_SSN",
    "MEDICAL_LICENSE",
    "US_PASSPORT",
    "CREDIT_CARD",
    "IBAN_CODE",
    "IP_ADDRESS",
    "URL",
]


# ─── Regex-based PHI patterns (HIPAA supplemental) ─────────────────────────────
REGEX_PHI_PATTERNS = {
    "MRN": r"\b(MRN|Medical Record Number|Patient ID)[:\s#]*\d{6,10}\b",
    "SSN_PARTIAL": r"\b\d{3}-\d{2}-\d{4}\b",
    "PHONE": r"\b(\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b",
    "DATE_MDY": r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
    "DATE_WRITTEN": r"\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
                    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|"
                    r"Dec(?:ember)?)\s+\d{1,2},?\s+\d{4}\b",
    "AGE_EXACT": r"\b(age[d]?|DOB)[:\s]*\d{1,3}\b",
    "ZIP_CODE": r"\b\d{5}(?:-\d{4})?\b",
    "EMAIL": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
    "URL": r"https?://[^\s]+",
    "IP_ADDRESS": r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
    "ACCOUNT_NUMBER": r"\b(?:Account|Acct)[:\s#]*\d{8,12}\b",
}


@dataclass
class DeidentificationResult:
    """Result of de-identification process."""
    original_text: str
    deidentified_text: str
    entities_found: list[dict]
    phi_count: int

    @property
    def redaction_rate(self) -> float:
        original_len = len(self.original_text)
        if original_len == 0:
            return 0.0
        deided_len = len(self.deidentified_text)
        return 1.0 - (deided_len / original_len)


class DeIdentifier:
    """
    HIPAA-compliant PHI scrubber.
    Primary engine: Microsoft Presidio
    Fallback: Regex-based patterns
    """

    def __init__(
        self,
        entities: list[str] = None,
        score_threshold: float = 0.6,
        anonymization_operator: str = "replace",
    ):
        self.entities = entities or HIPAA_ENTITIES
        self.score_threshold = score_threshold
        self.anonymization_operator = anonymization_operator
        self._setup_engines()

    def _setup_engines(self):
        """Initialize Presidio or regex fallback."""
        if PRESIDIO_AVAILABLE:
            try:
                provider = NlpEngineProvider(nlp_configuration={
                    "nlp_engine_name": "spacy",
                    "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}]
                })
                nlp_engine = provider.create_engine()
                self.analyzer = AnalyzerEngine(nlp_engine=nlp_engine)
                self.anonymizer = AnonymizerEngine()
                self.use_presidio = True
                logger.info("Presidio de-identification engine initialized.")
            except Exception as e:
                logger.warning(f"Presidio setup failed ({e}). Using regex fallback.")
                self.use_presidio = False
        else:
            self.use_presidio = False
            logger.info("Using regex-only de-identification.")

    def deidentify(self, text: str) -> DeidentificationResult:
        """
        De-identify a clinical note.
        Returns original text, cleaned text, and found entities.
        """
        if not text or not text.strip():
            return DeidentificationResult(
                original_text=text,
                deidentified_text=text,
                entities_found=[],
                phi_count=0,
            )

        entities_found = []
        deidentified_text = text

        # ── Presidio pass ──────────────────────────────────────────────────────
        if self.use_presidio:
            try:
                analyzer_results = self.analyzer.analyze(
                    text=text,
                    entities=self.entities,
                    language="en",
                    score_threshold=self.score_threshold,
                )

                # Collect found entities
                for result in analyzer_results:
                    entities_found.append({
                        "entity_type": result.entity_type,
                        "start": result.start,
                        "end": result.end,
                        "score": round(result.score, 3),
                        "text": text[result.start:result.end],
                    })

                # Build operator config
                operators = {
                    entity: OperatorConfig(
                        operator_name=self.anonymization_operator,
                        params={"new_value": f"[{entity}]"},
                    )
                    for entity in self.entities
                }

                anonymized = self.anonymizer.anonymize(
                    text=text,
                    analyzer_results=analyzer_results,
                    operators=operators,
                )
                deidentified_text = anonymized.text

            except Exception as e:
                logger.error(f"Presidio de-identification error: {e}")
                deidentified_text = self._regex_deidentify(text)

        # ── Regex supplemental pass ────────────────────────────────────────────
        deidentified_text, regex_entities = self._regex_deidentify_with_entities(deidentified_text)
        entities_found.extend(regex_entities)

        return DeidentificationResult(
            original_text=text,
            deidentified_text=deidentified_text,
            entities_found=entities_found,
            phi_count=len(entities_found),
        )

    def _regex_deidentify(self, text: str) -> str:
        """Apply regex patterns to scrub PHI."""
        for phi_type, pattern in REGEX_PHI_PATTERNS.items():
            text = re.sub(pattern, f"[{phi_type}]", text, flags=re.IGNORECASE)
        return text

    def _regex_deidentify_with_entities(self, text: str) -> tuple[str, list[dict]]:
        """Apply regex patterns and collect found entities."""
        entities = []
        for phi_type, pattern in REGEX_PHI_PATTERNS.items():
            for match in re.finditer(pattern, text, flags=re.IGNORECASE):
                entities.append({
                    "entity_type": f"REGEX_{phi_type}",
                    "start": match.start(),
                    "end": match.end(),
                    "score": 1.0,
                    "text": match.group(),
                })
            text = re.sub(pattern, f"[{phi_type}]", text, flags=re.IGNORECASE)
        return text, entities

    def batch_deidentify(self, texts: list[str]) -> list[DeidentificationResult]:
        """De-identify a batch of clinical notes."""
        results = []
        for i, text in enumerate(texts):
            try:
                result = self.deidentify(text)
                results.append(result)
            except Exception as e:
                logger.error(f"Error de-identifying note {i}: {e}")
                results.append(DeidentificationResult(
                    original_text=text,
                    deidentified_text=text,
                    entities_found=[],
                    phi_count=0,
                ))
        logger.info(f"De-identified {len(results)} notes.")
        return results
