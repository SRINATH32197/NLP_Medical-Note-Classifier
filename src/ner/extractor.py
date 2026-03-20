"""
ClinicalLens — Named Entity Recognition
Uses HuggingFace Transformers (BioBERT/ClinicalBERT) for clinical NER.
Extracts: CONDITION, SYMPTOM, MEDICATION, PROCEDURE, LAB_VALUE, ANATOMY.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
from loguru import logger

try:
    from transformers import pipeline, AutoTokenizer, AutoModelForTokenClassification
    import torch
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    logger.warning("Transformers not available. Using rule-based NER fallback.")


# ─── Entity type mappings ───────────────────────────────────────────────────────
# Map model-specific label prefixes to canonical entity types
LABEL_MAP = {
    "CONDITION": ["Disease", "DiseaseOrSyndrome", "Finding", "PathologicFunction",
                  "DISEASE", "DISORDER", "B-disease", "I-disease"],
    "SYMPTOM": ["SignOrSymptom", "SYMPTOM", "B-symptom", "I-symptom"],
    "MEDICATION": ["PharmacologicSubstance", "ClinicalDrug", "MEDICATION", "DRUG",
                   "B-drug", "I-drug", "B-medication", "I-medication"],
    "PROCEDURE": ["TherapeuticOrPreventiveProcedure", "DiagnosticProcedure",
                  "PROCEDURE", "B-procedure", "I-procedure"],
    "LAB_VALUE": ["LaboratoryOrTestResult", "ClinicalAttribute", "LAB", "B-lab", "I-lab"],
    "ANATOMY": ["AnatomicalStructure", "BodySystem", "ANATOMY", "B-anatomy", "I-anatomy"],
}

# Reverse map: label → canonical type
REVERSE_LABEL_MAP: dict[str, str] = {}
for canonical, labels in LABEL_MAP.items():
    for label in labels:
        REVERSE_LABEL_MAP[label.upper()] = canonical


# ─── Keyword-based fallback NER ─────────────────────────────────────────────────
KEYWORD_NER = {
    "CONDITION": [
        "diabetes", "hypertension", "asthma", "pneumonia", "sepsis", "anemia",
        "cancer", "tumor", "stroke", "myocardial infarction", "heart failure",
        "copd", "atrial fibrillation", "ckd", "osteoporosis", "hypothyroidism",
        "hyperlipidemia", "coronary artery disease", "depression", "anxiety",
        "schizophrenia", "epilepsy", "parkinson", "alzheimer", "cirrhosis",
        "hepatitis", "hiv", "tuberculosis", "gout", "arthritis", "lupus",
    ],
    "SYMPTOM": [
        "fever", "cough", "shortness of breath", "chest pain", "headache",
        "nausea", "vomiting", "diarrhea", "fatigue", "dizziness", "palpitations",
        "edema", "weakness", "pain", "dyspnea", "syncope", "hematuria",
        "confusion", "seizure", "tremor", "rigidity", "bradycardia",
    ],
    "MEDICATION": [
        "aspirin", "metformin", "lisinopril", "atorvastatin", "metoprolol",
        "amlodipine", "omeprazole", "levothyroxine", "albuterol", "warfarin",
        "insulin", "prednisone", "amoxicillin", "ciprofloxacin", "ibuprofen",
        "acetaminophen", "furosemide", "losartan", "pantoprazole", "gabapentin",
        "sertraline", "fluoxetine", "clopidogrel", "simvastatin", "morphine",
    ],
    "PROCEDURE": [
        "echocardiogram", "ecg", "mri", "ct scan", "x-ray", "biopsy",
        "colonoscopy", "endoscopy", "catheterization", "dialysis",
        "chemotherapy", "radiation therapy", "surgery", "appendectomy",
        "cholecystectomy", "angioplasty", "bypass", "arthroplasty",
    ],
    "LAB_VALUE": [
        "hemoglobin", "hematocrit", "white blood cell", "platelet", "creatinine",
        "bun", "sodium", "potassium", "glucose", "hba1c", "alt", "ast",
        "bilirubin", "albumin", "troponin", "bnp", "d-dimer", "inr", "psa",
    ],
    "ANATOMY": [
        "heart", "lung", "liver", "kidney", "brain", "stomach", "colon",
        "thyroid", "pancreas", "spleen", "bladder", "prostate", "uterus",
        "breast", "appendix", "gallbladder", "aorta", "artery", "vein",
    ],
}


@dataclass
class Entity:
    """A named entity extracted from clinical text."""
    text: str
    label: str          # Canonical label: CONDITION, SYMPTOM, etc.
    start: int
    end: int
    score: float = 1.0
    negated: bool = False
    umls_id: Optional[str] = None
    umls_name: Optional[str] = None
    icd10_code: Optional[str] = None


class ClinicalNERExtractor:
    """
    Clinical Named Entity Recognizer.
    Primary: HuggingFace transformer-based NER (BioBERT / ClinicalBERT / Med7)
    Fallback: Rule-based keyword matching
    """

    def __init__(
        self,
        model_name: str = "d4data/biomedical-ner-all",
        confidence_threshold: float = 0.75,
        use_gpu: bool = False,
    ):
        self.model_name = model_name
        self.confidence_threshold = confidence_threshold
        self.device = 0 if (use_gpu and TRANSFORMERS_AVAILABLE
                            and torch.cuda.is_available()) else -1
        self.ner_pipeline = None
        self._load_model()

    def _load_model(self):
        """Load the NER model pipeline."""
        if not TRANSFORMERS_AVAILABLE:
            logger.warning("Transformers unavailable. Using keyword-based NER only.")
            return

        models_to_try = [
            self.model_name,
            "allenai/scibert_scivocab_uncased",
            "dslim/bert-base-NER",
        ]

        for model in models_to_try:
            try:
                self.ner_pipeline = pipeline(
                    task="ner",
                    model=model,
                    tokenizer=model,
                    aggregation_strategy="simple",
                    device=self.device,
                )
                logger.info(f"NER model loaded: {model}")
                return
            except Exception as e:
                logger.warning(f"Could not load NER model {model}: {e}")

        logger.warning("All NER models failed. Using keyword-based fallback.")

    def extract(self, text: str) -> list[Entity]:
        """Extract named entities from clinical text."""
        if not text or not text.strip():
            return []

        entities = []

        # ── Transformer-based NER ────────────────────────────────────────────
        if self.ner_pipeline:
            try:
                # Process in chunks for long texts
                chunks = self._chunk_text(text, max_len=450, overlap=50)
                offset = 0

                for chunk_text, chunk_offset in chunks:
                    raw_entities = self.ner_pipeline(chunk_text)
                    for ent in raw_entities:
                        if ent["score"] < self.confidence_threshold:
                            continue
                        label = self._map_label(ent["entity_group"])
                        if label is None:
                            continue
                        entities.append(Entity(
                            text=ent["word"].strip(),
                            label=label,
                            start=ent["start"] + chunk_offset,
                            end=ent["end"] + chunk_offset,
                            score=round(ent["score"], 4),
                        ))
            except Exception as e:
                logger.error(f"Transformer NER error: {e}. Falling back to keywords.")
                entities = self._keyword_extract(text)
        else:
            entities = self._keyword_extract(text)

        # Deduplicate
        entities = self._deduplicate(entities)
        logger.debug(f"Extracted {len(entities)} entities from text of length {len(text)}")
        return entities

    def _chunk_text(self, text: str, max_len: int = 450, overlap: int = 50):
        """Split long text into overlapping chunks by words."""
        words = text.split()
        chunks = []
        start = 0
        char_offset = 0

        while start < len(words):
            end = min(start + max_len, len(words))
            chunk = " ".join(words[start:end])
            chunks.append((chunk, char_offset))

            # Compute next char offset
            char_offset += len(" ".join(words[start:end - overlap])) + 1
            start = end - overlap
            if start >= len(words):
                break

        return chunks if chunks else [(text, 0)]

    def _map_label(self, raw_label: str) -> Optional[str]:
        """Map model-specific labels to canonical entity types."""
        upper = raw_label.upper().strip()
        # Direct match
        if upper in REVERSE_LABEL_MAP:
            return REVERSE_LABEL_MAP[upper]
        # Prefix match (B-DISEASE → DISEASE)
        for pfx in ["B-", "I-"]:
            if upper.startswith(pfx):
                base = upper[2:]
                if base in REVERSE_LABEL_MAP:
                    return REVERSE_LABEL_MAP[base]
        # Canonical type direct match
        if upper in LABEL_MAP:
            return upper
        return None

    def _keyword_extract(self, text: str) -> list[Entity]:
        """Rule-based keyword NER fallback."""
        import re
        entities = []
        text_lower = text.lower()

        for label, keywords in KEYWORD_NER.items():
            for keyword in keywords:
                for match in re.finditer(r"\b" + re.escape(keyword) + r"\b", text_lower):
                    entities.append(Entity(
                        text=text[match.start():match.end()],
                        label=label,
                        start=match.start(),
                        end=match.end(),
                        score=0.9,
                    ))
        return entities

    def _deduplicate(self, entities: list[Entity]) -> list[Entity]:
        """Remove duplicate/overlapping entities, keeping highest confidence."""
        if not entities:
            return []

        # Sort by score descending
        entities = sorted(entities, key=lambda e: e.score, reverse=True)
        seen_spans = []
        unique = []

        for ent in entities:
            overlap = False
            for s, e in seen_spans:
                if not (ent.end <= s or ent.start >= e):
                    overlap = True
                    break
            if not overlap:
                unique.append(ent)
                seen_spans.append((ent.start, ent.end))

        return sorted(unique, key=lambda e: e.start)

    def extract_batch(self, texts: list[str]) -> list[list[Entity]]:
        """Extract entities from a batch of texts."""
        return [self.extract(text) for text in texts]
