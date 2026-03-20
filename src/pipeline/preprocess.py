"""
ClinicalLens — Clinical Text Preprocessing
SciSpacy + MedSpacy tokenization, sentence segmentation, abbreviation expansion.
"""
import re
from typing import Optional
from dataclasses import dataclass, field
from loguru import logger

try:
    import spacy
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False
    logger.warning("spaCy not available. Using basic preprocessing.")


# ─── Clinical abbreviations dictionary ─────────────────────────────────────────
CLINICAL_ABBREVIATIONS = {
    "pt": "patient",
    "hx": "history",
    "dx": "diagnosis",
    "rx": "prescription",
    "sx": "symptoms",
    "tx": "treatment",
    "fx": "fracture",
    "px": "prognosis",
    "sob": "shortness of breath",
    "cp": "chest pain",
    "ha": "headache",
    "n/v": "nausea and vomiting",
    "n/a": "not available",
    "w/o": "without",
    "b/l": "bilateral",
    "c/o": "complains of",
    "h/o": "history of",
    "f/u": "follow up",
    "yo": "year old",
    "y/o": "year old",
    "m/f": "male female",
    "wbc": "white blood cell",
    "rbc": "red blood cell",
    "hgb": "hemoglobin",
    "hct": "hematocrit",
    "ekg": "electrocardiogram",
    "ecg": "electrocardiogram",
    "bp": "blood pressure",
    "hr": "heart rate",
    "rr": "respiratory rate",
    "o2": "oxygen",
    "spo2": "oxygen saturation",
    "temp": "temperature",
    "wt": "weight",
    "ht": "height",
    "bmi": "body mass index",
    "uri": "upper respiratory infection",
    "uti": "urinary tract infection",
    "cad": "coronary artery disease",
    "chf": "congestive heart failure",
    "copd": "chronic obstructive pulmonary disease",
    "dm": "diabetes mellitus",
    "htn": "hypertension",
    "mi": "myocardial infarction",
    "cva": "cerebrovascular accident",
    "tia": "transient ischemic attack",
    "ckd": "chronic kidney disease",
    "aki": "acute kidney injury",
    "pe": "pulmonary embolism",
    "dvt": "deep vein thrombosis",
    "afib": "atrial fibrillation",
    "gerd": "gastroesophageal reflux disease",
    "ibd": "inflammatory bowel disease",
    "ra": "rheumatoid arthritis",
    "sle": "systemic lupus erythematosus",
    "ms": "multiple sclerosis",
    "prn": "as needed",
    "qd": "once daily",
    "bid": "twice daily",
    "tid": "three times daily",
    "qid": "four times daily",
    "iv": "intravenous",
    "im": "intramuscular",
    "po": "by mouth",
    "mg": "milligrams",
    "mcg": "micrograms",
    "ml": "milliliters",
}


@dataclass
class ProcessedNote:
    """Pre-processed clinical note ready for NER/classification."""
    note_id: str
    original_text: str
    cleaned_text: str
    sentences: list[str] = field(default_factory=list)
    tokens: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


class ClinicalPreprocessor:
    """
    Clinical text preprocessor using SciSpacy + MedSpacy.
    Handles tokenization, sentence segmentation, abbreviation expansion,
    and clinical-specific text normalization.
    """

    def __init__(self, model: str = "en_core_web_sm", expand_abbrev: bool = True):
        self.expand_abbrev = expand_abbrev
        self.nlp = None

        if SPACY_AVAILABLE:
            self._load_spacy_model(model)

    def _load_spacy_model(self, model: str):
        """Load SciSpacy model with fallbacks."""
        models_to_try = [
            "en_core_sci_sm",     # SciSpacy small
            "en_core_sci_lg",     # SciSpacy large
            model,                # User-specified
            "en_core_web_sm",     # Standard spaCy fallback
        ]
        for m in models_to_try:
            try:
                self.nlp = spacy.load(m)
                logger.info(f"Loaded spaCy model: {m}")
                return
            except OSError:
                continue
        logger.warning("No spaCy model loaded. Using regex-only preprocessing.")

    # ─── Core preprocessing ─────────────────────────────────────────────────────
    def preprocess(self, text: str, note_id: str = "note") -> ProcessedNote:
        """Full preprocessing pipeline for a single clinical note."""
        if not text or not text.strip():
            return ProcessedNote(note_id=note_id, original_text=text, cleaned_text="")

        # Step 1: Basic cleaning
        cleaned = self._basic_clean(text)

        # Step 2: Expand abbreviations
        if self.expand_abbrev:
            cleaned = self._expand_abbreviations(cleaned)

        # Step 3: Sentence segmentation + tokenization
        sentences = []
        tokens = []

        if self.nlp:
            try:
                doc = self.nlp(cleaned[:100000])  # Limit for very long notes
                sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
                tokens = [token.text for token in doc if not token.is_space]
            except Exception as e:
                logger.warning(f"spaCy processing failed ({e}). Using regex fallback.")
                sentences = self._regex_sentencize(cleaned)
                tokens = cleaned.split()
        else:
            sentences = self._regex_sentencize(cleaned)
            tokens = cleaned.split()

        return ProcessedNote(
            note_id=note_id,
            original_text=text,
            cleaned_text=cleaned,
            sentences=sentences,
            tokens=tokens,
            metadata={"sentence_count": len(sentences), "token_count": len(tokens)},
        )

    def _basic_clean(self, text: str) -> str:
        """Clean raw clinical text."""
        # Normalize whitespace
        text = re.sub(r"\r\n|\r", "\n", text)
        text = re.sub(r"[^\S\n]+", " ", text)          # Multiple spaces → single
        text = re.sub(r"\n{3,}", "\n\n", text)          # > 2 newlines → 2

        # Remove form feeds and other control characters
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)

        # Normalize clinical separators
        text = re.sub(r"[-_]{3,}", " ", text)            # Long separators
        text = re.sub(r"\*{2,}", "", text)               # Multiple asterisks

        # Fix common OCR / transcription issues
        text = text.replace("l/0", "1/0")               # OCR l vs 1

        return text.strip()

    def _expand_abbreviations(self, text: str) -> str:
        """Expand common clinical abbreviations."""
        words = text.split()
        expanded = []
        for word in words:
            lower = word.lower().rstrip(".,;:")
            if lower in CLINICAL_ABBREVIATIONS:
                expanded.append(CLINICAL_ABBREVIATIONS[lower])
            else:
                expanded.append(word)
        return " ".join(expanded)

    def _regex_sentencize(self, text: str) -> list[str]:
        """Fallback sentence segmentation using regex."""
        # Split on period/exclamation/question mark followed by space+capital
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)
        # Also split on newline-separated sections
        result = []
        for sent in sentences:
            sub = [s.strip() for s in sent.split("\n") if s.strip()]
            result.extend(sub)
        return result

    def batch_preprocess(self, texts: list[str], note_ids: list[str] = None) -> list[ProcessedNote]:
        """Preprocess a batch of clinical notes."""
        if note_ids is None:
            note_ids = [f"note_{i:05d}" for i in range(len(texts))]

        results = []
        for note_id, text in zip(note_ids, texts):
            try:
                results.append(self.preprocess(text, note_id))
            except Exception as e:
                logger.error(f"Error preprocessing note {note_id}: {e}")
                results.append(ProcessedNote(note_id=note_id, original_text=text, cleaned_text=text))

        logger.info(f"Preprocessed {len(results)} notes.")
        return results
