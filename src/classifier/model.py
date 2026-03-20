"""
ClinicalLens — Note Classifier Model
Fine-tuned ClinicalBERT/RoBERTa for ICD-10 chapter classification and phenotype labeling.
"""
from __future__ import annotations
import json
from pathlib import Path
from dataclasses import dataclass
from typing import Optional
from loguru import logger

try:
    import torch
    import torch.nn as nn
    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification,
        pipeline as hf_pipeline,
    )
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    logger.warning("Transformers not available. Using rule-based classifier.")

try:
    import mlflow
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False


# ─── ICD-10 Chapter Labels ──────────────────────────────────────────────────────
ICD10_CHAPTERS = {
    0: ("I", "Infectious and Parasitic Diseases"),
    1: ("II", "Neoplasms"),
    2: ("III", "Blood and Immune Disorders"),
    3: ("IV", "Endocrine and Metabolic Diseases"),
    4: ("V", "Mental and Behavioural Disorders"),
    5: ("VI", "Nervous System Diseases"),
    6: ("VII", "Eye Disorders"),
    7: ("VIII", "Ear Disorders"),
    8: ("IX", "Circulatory System Diseases"),
    9: ("X", "Respiratory System Diseases"),
    10: ("XI", "Digestive System Diseases"),
    11: ("XII", "Skin Disorders"),
    12: ("XIII", "Musculoskeletal Disorders"),
    13: ("XIV", "Genitourinary Disorders"),
    14: ("XV", "Pregnancy and Childbirth"),
    15: ("XVI", "Perinatal Conditions"),
    16: ("XVII", "Congenital Anomalies"),
    17: ("XVIII", "Symptoms and Signs"),
    18: ("XIX", "Injury and Poisoning"),
    19: ("XX", "External Causes"),
}

# ─── Phenotype Labels ────────────────────────────────────────────────────────────
PHENOTYPE_LABELS = [
    "Cardiovascular", "Respiratory", "Endocrine", "Neurological", "Oncological",
    "Infectious", "Gastrointestinal", "Musculoskeletal", "Renal", "Psychiatric",
    "Dermatological", "Immunological", "Hematological", "Obstetric", "Trauma",
    "Metabolic", "Ophthalmologic", "Otolaryngological", "Genitourinary", "Unspecified",
]

# ─── Keyword-based rule classifier (fallback) ───────────────────────────────────
CHAPTER_KEYWORDS = {
    0: ["infection", "bacteria", "virus", "sepsis", "fever", "hiv", "tuberculosis", "malaria"],
    1: ["cancer", "tumor", "carcinoma", "neoplasm", "malignant", "lymphoma", "leukemia", "metastasis"],
    2: ["anemia", "thrombocytopenia", "leukopenia", "coagulopathy", "hemophilia", "lymphadenopathy"],
    3: ["diabetes", "thyroid", "obesity", "metabolic", "adrenal", "hyperlipidemia", "hypothyroidism"],
    4: ["depression", "anxiety", "schizophrenia", "bipolar", "psychosis", "dementia", "adhd"],
    5: ["stroke", "parkinson", "epilepsy", "migraine", "neuropathy", "multiple sclerosis", "alzheimer"],
    6: ["glaucoma", "cataract", "retinopathy", "vision", "blindness", "macular"],
    7: ["hearing", "tinnitus", "otitis", "vertigo", "deafness"],
    8: ["hypertension", "heart failure", "myocardial", "arrhythmia", "atrial fibrillation", "coronary"],
    9: ["asthma", "copd", "pneumonia", "bronchitis", "respiratory", "lung", "dyspnea"],
    10: ["gastritis", "colitis", "hepatitis", "cirrhosis", "pancreatitis", "bowel", "liver"],
    11: ["rash", "dermatitis", "psoriasis", "eczema", "cellulitis", "wound"],
    12: ["arthritis", "fracture", "osteoporosis", "spondylosis", "joint", "bone"],
    13: ["kidney", "renal", "nephritis", "urinary", "bladder", "prostate"],
    14: ["pregnancy", "obstetric", "prenatal", "postpartum", "cesarean", "labor"],
    15: ["neonate", "newborn", "infant", "neonatal", "perinatal", "premature"],
    16: ["congenital", "chromosome", "genetic", "anomaly", "malformation"],
    17: ["symptom", "sign", "pain", "fatigue", "nausea", "dizziness", "malaise"],
    18: ["injury", "fracture", "trauma", "laceration", "burn", "poisoning", "overdose"],
    19: ["accident", "fall", "motor vehicle", "environmental", "assault"],
}


@dataclass
class ClassificationResult:
    """Result of note classification."""
    note_id: str
    text_snippet: str
    icd10_chapter: str
    icd10_name: str
    phenotype: str
    confidence: float
    top_predictions: list[dict]
    model_used: str = "rule_based"


class NoteClassifier:
    """
    Clinical note classifier.
    Assigns ICD-10 chapter and phenotype label to clinical notes.
    Primary: Fine-tuned ClinicalBERT/RoBERTa via HuggingFace
    Fallback:  TF-IDF + keyword-based rule classifier
    """

    def __init__(
        self,
        model_name: str = "emilyalsentzer/Bio_ClinicalBERT",
        num_labels: int = 20,
        max_length: int = 512,
        confidence_threshold: float = 0.5,
        use_gpu: bool = False,
        model_path: Optional[str] = None,
    ):
        self.model_name = model_name
        self.num_labels = num_labels
        self.max_length = max_length
        self.confidence_threshold = confidence_threshold
        self.device = 0 if (use_gpu and TRANSFORMERS_AVAILABLE
                            and torch.cuda.is_available()) else -1
        self.model_path = model_path
        self.classifier = None
        self.tokenizer = None
        self.model = None
        self._load_model()

    def _load_model(self):
        """Load the classification model."""
        if not TRANSFORMERS_AVAILABLE:
            logger.warning("Using rule-based classifier.")
            return

        # Try loading from saved path first
        if self.model_path and Path(self.model_path).exists():
            try:
                self._load_from_path(self.model_path)
                return
            except Exception as e:
                logger.warning(f"Could not load from path {self.model_path}: {e}")

        # Zero-shot classification as fallback (no fine-tuning needed)
        try:
            self.classifier = hf_pipeline(
                "zero-shot-classification",
                model="cross-encoder/nli-MiniLM2-L6-H768",
                device=self.device,
            )
            self.model_type = "zero_shot"
            logger.info("Using zero-shot classification pipeline.")
        except Exception as e:
            logger.warning(f"Zero-shot classifier unavailable ({e}). Using rule-based.")
            self.model_type = "rule_based"

    def _load_from_path(self, path: str):
        """Load fine-tuned model from local path."""
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path)
        self.model_type = "fine_tuned"
        logger.info(f"Loaded fine-tuned model from: {path}")

    def classify(self, text: str, note_id: str = "note") -> ClassificationResult:
        """Classify a clinical note → ICD-10 chapter + phenotype + confidence."""
        if not text or not text.strip():
            raise ValueError("Cannot classify empty text.")

        snippet = text[:200] + "..." if len(text) > 200 else text

        # ── Zero-shot classification ─────────────────────────────────────────
        if hasattr(self, "model_type") and self.model_type == "zero_shot" and self.classifier:
            return self._zero_shot_classify(text, note_id, snippet)

        # ── Fine-tuned model ─────────────────────────────────────────────────
        if hasattr(self, "model_type") and self.model_type == "fine_tuned" and self.model:
            return self._fine_tuned_classify(text, note_id, snippet)

        # ── Rule-based fallback ──────────────────────────────────────────────
        return self._rule_based_classify(text, note_id, snippet)

    def _zero_shot_classify(self, text: str, note_id: str, snippet: str) -> ClassificationResult:
        """Zero-shot classification using NLI model."""
        chapter_names = [v[1] for v in ICD10_CHAPTERS.values()]
        truncated = text[:800]  # Zero-shot is slow; truncate

        try:
            result = self.classifier(truncated, candidate_labels=chapter_names)
            top_label = result["labels"][0]
            top_score = result["scores"][0]

            # Find chapter index
            chapter_idx = next(
                (i for i, (ch, name) in ICD10_CHAPTERS.items() if name == top_label), 17
            )
            chapter_code, chapter_name = ICD10_CHAPTERS[chapter_idx]
            phenotype = PHENOTYPE_LABELS[min(chapter_idx, len(PHENOTYPE_LABELS) - 1)]

            top_predictions = [
                {"rank": i + 1, "chapter": result["labels"][i],
                 "score": round(result["scores"][i], 4)}
                for i in range(min(5, len(result["labels"])))
            ]

            return ClassificationResult(
                note_id=note_id,
                text_snippet=snippet,
                icd10_chapter=chapter_code,
                icd10_name=chapter_name,
                phenotype=phenotype,
                confidence=round(top_score, 4),
                top_predictions=top_predictions,
                model_used="zero_shot_nli",
            )
        except Exception as e:
            logger.error(f"Zero-shot classification error: {e}")
            return self._rule_based_classify(text, note_id, snippet)

    def _fine_tuned_classify(self, text: str, note_id: str, snippet: str) -> ClassificationResult:
        """Classification using fine-tuned transformer model."""
        inputs = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
            padding=True,
        )

        with torch.no_grad():
            logits = self.model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)[0].tolist()

        top_idx = probs.index(max(probs))
        chapter_code, chapter_name = ICD10_CHAPTERS.get(top_idx, ("XVIII", "Symptoms and Signs"))
        phenotype = PHENOTYPE_LABELS[min(top_idx, len(PHENOTYPE_LABELS) - 1)]

        top_indices = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)[:5]
        top_predictions = [
            {"rank": r + 1, "chapter": ICD10_CHAPTERS.get(i, ("?", "Unknown"))[1],
             "score": round(probs[i], 4)}
            for r, i in enumerate(top_indices)
        ]

        return ClassificationResult(
            note_id=note_id,
            text_snippet=snippet,
            icd10_chapter=chapter_code,
            icd10_name=chapter_name,
            phenotype=phenotype,
            confidence=round(max(probs), 4),
            top_predictions=top_predictions,
            model_used="fine_tuned_bert",
        )

    def _rule_based_classify(self, text: str, note_id: str, snippet: str) -> ClassificationResult:
        """Keyword-based rule classifier fallback."""
        text_lower = text.lower()
        scores = {}

        for chapter_idx, keywords in CHAPTER_KEYWORDS.items():
            score = sum(text_lower.count(kw) for kw in keywords)
            scores[chapter_idx] = score

        top_idx = max(scores, key=scores.get)
        total = sum(scores.values()) or 1
        confidence = round(scores[top_idx] / total, 4) if total > 0 else 0.5
        confidence = min(max(confidence, 0.3), 0.85)  # Clip confidence for rule-based

        chapter_code, chapter_name = ICD10_CHAPTERS.get(top_idx, ("XVIII", "Symptoms and Signs"))
        phenotype = PHENOTYPE_LABELS[min(top_idx, len(PHENOTYPE_LABELS) - 1)]

        sorted_chapters = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:5]
        top_predictions = [
            {"rank": r + 1,
             "chapter": ICD10_CHAPTERS.get(i, ("?", "Unknown"))[1],
             "score": round(s / total, 4)}
            for r, (i, s) in enumerate(sorted_chapters)
        ]

        return ClassificationResult(
            note_id=note_id,
            text_snippet=snippet,
            icd10_chapter=chapter_code,
            icd10_name=chapter_name,
            phenotype=phenotype,
            confidence=confidence,
            top_predictions=top_predictions,
            model_used="rule_based_keywords",
        )

    def classify_batch(self, texts: list[str], note_ids: list[str] = None) -> list[ClassificationResult]:
        """Classify a batch of clinical notes."""
        if note_ids is None:
            note_ids = [f"note_{i:05d}" for i in range(len(texts))]
        return [self.classify(text, note_id) for text, note_id in zip(texts, note_ids)]
