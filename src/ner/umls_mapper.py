"""
ClinicalLens — UMLS/SNOMED Concept Normalization
Maps extracted entity text to standard UMLS CUIs and SNOMED-CT concept IDs.
Uses a curated local dictionary + fuzzy matching fallback.
"""
from __future__ import annotations
import re
from dataclasses import dataclass
from typing import Optional
from loguru import logger

try:
    from difflib import get_close_matches
    FUZZY_AVAILABLE = True
except ImportError:
    FUZZY_AVAILABLE = False

from src.ner.extractor import Entity


@dataclass
class UMLSConcept:
    """A UMLS/SNOMED concept mapping."""
    cui: str            # UMLS Concept Unique Identifier
    name: str           # Preferred name
    snomed_id: Optional[str] = None
    icd10_code: Optional[str] = None
    semantic_type: Optional[str] = None
    definition: Optional[str] = None


# ─── Curated UMLS concept dictionary ───────────────────────────────────────────
# Format: normalized_term → UMLSConcept
# This is a representative subset. In production, use QuickUMLS or MetaMap.
UMLS_DICTIONARY: dict[str, UMLSConcept] = {
    # Conditions
    "diabetes mellitus": UMLSConcept("C0011849", "Diabetes Mellitus", "73211009", "E11", "Disease"),
    "type 2 diabetes": UMLSConcept("C0011860", "Type 2 Diabetes Mellitus", "44054006", "E11.9", "Disease"),
    "hypertension": UMLSConcept("C0020538", "Hypertension", "38341003", "I10", "Disease"),
    "asthma": UMLSConcept("C0004096", "Asthma", "195967001", "J45.9", "Disease"),
    "pneumonia": UMLSConcept("C0032285", "Pneumonia", "233604007", "J18.9", "Disease"),
    "sepsis": UMLSConcept("C0243026", "Sepsis", "91302008", "A41.9", "Disease"),
    "anemia": UMLSConcept("C0002871", "Anemia", "271737000", "D64.9", "Disease"),
    "myocardial infarction": UMLSConcept("C0027051", "Myocardial Infarction", "22298006", "I21.9", "Disease"),
    "heart failure": UMLSConcept("C0018801", "Heart Failure", "84114007", "I50.9", "Disease"),
    "stroke": UMLSConcept("C0038454", "Stroke", "230690007", "I63.9", "Disease"),
    "copd": UMLSConcept("C0024117", "Chronic Obstructive Pulmonary Disease", "13645005", "J44.9", "Disease"),
    "atrial fibrillation": UMLSConcept("C0004238", "Atrial Fibrillation", "49436004", "I48.91", "Disease"),
    "chronic kidney disease": UMLSConcept("C1561643", "Chronic Kidney Disease", "709044004", "N18.9", "Disease"),
    "hypothyroidism": UMLSConcept("C0020676", "Hypothyroidism", "40930008", "E03.9", "Disease"),
    "hyperlipidemia": UMLSConcept("C0020473", "Hyperlipidemia", "55822004", "E78.5", "Disease"),
    "depression": UMLSConcept("C0011570", "Depression", "35489007", "F32.9", "Mental"),
    "anxiety": UMLSConcept("C0003467", "Anxiety Disorder", "48694002", "F41.9", "Mental"),
    "cancer": UMLSConcept("C0006826", "Malignant Neoplasm", "363346000", "C80.1", "Neoplasm"),
    "hepatitis": UMLSConcept("C0019159", "Hepatitis", "40468003", "B19.9", "Disease"),
    "cirrhosis": UMLSConcept("C0023890", "Hepatic Cirrhosis", "19943007", "K74.6", "Disease"),
    "gout": UMLSConcept("C0018099", "Gout", "90560007", "M10.9", "Disease"),
    "arthritis": UMLSConcept("C0003864", "Arthritis", "57676002", "M13.9", "Disease"),
    "osteoporosis": UMLSConcept("C0029456", "Osteoporosis", "64859006", "M81.0", "Disease"),
    "epilepsy": UMLSConcept("C0014544", "Epilepsy", "84757009", "G40.9", "Disease"),

    # Symptoms
    "fever": UMLSConcept("C0015967", "Fever", "386661006", "R50.9", "Sign/Symptom"),
    "cough": UMLSConcept("C0010200", "Cough", "49727002", "R05", "Sign/Symptom"),
    "shortness of breath": UMLSConcept("C0013404", "Dyspnea", "267036007", "R06.0", "Sign/Symptom"),
    "dyspnea": UMLSConcept("C0013404", "Dyspnea", "267036007", "R06.0", "Sign/Symptom"),
    "chest pain": UMLSConcept("C0008031", "Chest Pain", "29857009", "R07.9", "Sign/Symptom"),
    "headache": UMLSConcept("C0018681", "Headache", "25064002", "R51", "Sign/Symptom"),
    "nausea": UMLSConcept("C0027497", "Nausea", "422587007", "R11.0", "Sign/Symptom"),
    "vomiting": UMLSConcept("C0042963", "Vomiting", "422400008", "R11.1", "Sign/Symptom"),
    "fatigue": UMLSConcept("C0015672", "Fatigue", "84229001", "R53.81", "Sign/Symptom"),
    "dizziness": UMLSConcept("C0012833", "Dizziness", "404640003", "R42", "Sign/Symptom"),
    "edema": UMLSConcept("C0013604", "Edema", "267038004", "R60.9", "Sign/Symptom"),
    "pain": UMLSConcept("C0030193", "Pain", "22253000", "R52", "Sign/Symptom"),
    "seizure": UMLSConcept("C0036572", "Seizure", "91175000", "R56.9", "Sign/Symptom"),

    # Medications
    "aspirin": UMLSConcept("C0004057", "Aspirin", "387458008", None, "PharmSubstance"),
    "metformin": UMLSConcept("C0025598", "Metformin", "372567009", None, "PharmSubstance"),
    "lisinopril": UMLSConcept("C0065374", "Lisinopril", "386872004", None, "PharmSubstance"),
    "atorvastatin": UMLSConcept("C0286651", "Atorvastatin", "373444002", None, "PharmSubstance"),
    "metoprolol": UMLSConcept("C0025859", "Metoprolol", "372826007", None, "PharmSubstance"),
    "warfarin": UMLSConcept("C0043031", "Warfarin", "372756006", None, "PharmSubstance"),
    "insulin": UMLSConcept("C0021641", "Insulin", "67822003", None, "PharmSubstance"),
    "albuterol": UMLSConcept("C0001927", "Albuterol", "372897005", None, "PharmSubstance"),
    "omeprazole": UMLSConcept("C0028978", "Omeprazole", "372718005", None, "PharmSubstance"),
    "prednisone": UMLSConcept("C0032952", "Prednisone", "116602009", None, "PharmSubstance"),

    # Lab values
    "hemoglobin": UMLSConcept("C0019046", "Hemoglobin", "259695003", None, "LabTest"),
    "creatinine": UMLSConcept("C0010294", "Creatinine", "70901006", None, "LabTest"),
    "glucose": UMLSConcept("C0017725", "Glucose", "67079006", None, "LabTest"),
    "hba1c": UMLSConcept("C0392884", "Glycated Hemoglobin A1c", "43396009", None, "LabTest"),
    "troponin": UMLSConcept("C0041199", "Troponin", "102700006", None, "LabTest"),
    "sodium": UMLSConcept("C0037473", "Sodium", "39972003", None, "LabTest"),
    "potassium": UMLSConcept("C0032821", "Potassium", "88480006", None, "LabTest"),

    # Anatomy
    "heart": UMLSConcept("C0018787", "Heart", "80891009", None, "AnatomicalStructure"),
    "lung": UMLSConcept("C0024109", "Lung", "39607008", None, "AnatomicalStructure"),
    "liver": UMLSConcept("C0023884", "Liver", "10200004", None, "AnatomicalStructure"),
    "kidney": UMLSConcept("C0022646", "Kidney", "64033007", None, "AnatomicalStructure"),
    "brain": UMLSConcept("C0006104", "Brain", "12738006", None, "AnatomicalStructure"),
}


class UMLSMapper:
    """
    Maps extracted entity text to UMLS/SNOMED-CT concepts.
    Uses exact matching, normalized matching, and fuzzy matching as fallback.
    """

    def __init__(self, fuzzy_cutoff: float = 0.8):
        self.fuzzy_cutoff = fuzzy_cutoff
        self._build_index()

    def _build_index(self):
        """Build a fast lookup index."""
        self.exact_index = {k.lower(): v for k, v in UMLS_DICTIONARY.items()}
        # Also index by SNOMED name
        for concept in UMLS_DICTIONARY.values():
            self.exact_index[concept.name.lower()] = concept
        logger.info(f"UMLS index built: {len(self.exact_index)} entries")

    def map_term(self, term: str) -> Optional[UMLSConcept]:
        """Map a single term to its UMLS concept."""
        if not term:
            return None

        normalized = self._normalize(term)

        # 1. Exact match
        if normalized in self.exact_index:
            return self.exact_index[normalized]

        # 2. Stemmed/partial match
        for key, concept in self.exact_index.items():
            if normalized in key or key in normalized:
                return concept

        # 3. Fuzzy match
        if FUZZY_AVAILABLE and len(normalized) > 3:
            matches = get_close_matches(normalized, list(self.exact_index.keys()),
                                        n=1, cutoff=self.fuzzy_cutoff)
            if matches:
                return self.exact_index[matches[0]]

        return None

    def _normalize(self, text: str) -> str:
        """Normalize text for matching."""
        text = text.lower().strip()
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"[^\w\s]", "", text)
        return text

    def map_entities(self, entities: list[Entity]) -> list[Entity]:
        """Map UMLS concepts to a list of entities in-place."""
        mapped = 0
        for entity in entities:
            concept = self.map_term(entity.text)
            if concept:
                entity.umls_id = concept.cui
                entity.umls_name = concept.name
                entity.icd10_code = concept.icd10_code
                mapped += 1

        logger.debug(f"UMLS mapping: {mapped}/{len(entities)} entities mapped.")
        return entities

    def get_icd10_for_term(self, term: str) -> Optional[str]:
        """Get ICD-10 code for a given term."""
        concept = self.map_term(term)
        return concept.icd10_code if concept else None

    def get_snomed_for_term(self, term: str) -> Optional[str]:
        """Get SNOMED-CT ID for a given term."""
        concept = self.map_term(term)
        return concept.snomed_id if concept else None
