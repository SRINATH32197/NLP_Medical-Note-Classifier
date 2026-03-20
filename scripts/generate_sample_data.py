"""
ClinicalLens — Sample Data Generator
Generates synthetic clinical notes for demonstration and testing.
Inspired by Synthea and MTSamples.
"""
import random
from typing import List, Dict

# ─── Mock Data Components ──────────────────────────────────────────────────────
PATIENTS = ["John Doe", "Jane Smith", "Robert Brown", "Emily Davis", "Michael Wilson"]
TYPES = ["Discharge Summary", "Physician Note", "Radiology Report", "Progress Note"]

PHENOTYPES = {
    "Cardiovascular": {
        "conditions": ["hypertension", "coronary artery disease", "myocardial infarction", "atrial fibrillation", "heart failure"],
        "symptoms": ["chest pain", "shortness of breath", "diaphoresis", "palpitations", "edema"],
        "meds": ["lisinopril", "atorvastatin", "metoprolol", "aspirin", "furosemide"],
        "template": "Patient with history of {c1} and {c2} presents with {s1} and {s2}. Currently on {m1}."
    },
    "Respiratory": {
        "conditions": ["asthma", "COPD", "pneumonia", "bronchitis", "pulmonary embolism"],
        "symptoms": ["cough", "wheezing", "dyspnea", "fever", "sputum production"],
        "meds": ["albuterol", "prednisone", "azithromycin", "fluticasone", "montelukast"],
        "template": "A 54-year-old female with {c1} presents with worsening {s1}. Exam shows diminished breath sounds. Patient denies {s_neg}."
    },
    "Endocrine": {
        "conditions": ["type 2 diabetes", "hypothyroidism", "obesity", "hyperlipidemia", "metabolic syndrome"],
        "symptoms": ["fatigue", "polyuria", "polydipsia", "weight gain", "blurry vision"],
        "meds": ["metformin", "levothyroxine", "insulin glargine", "semaglutide", "sitagliptin"],
        "template": "Follow-up for {c1} and {c2}. Patient reports {s1} but denies {s_neg}. HbA1c is elevated."
    }
}


def generate_sample_notes(n: int = 10) -> List[Dict]:
    """Generates a list of n synthetic clinical notes."""
    notes = []
    for i in range(n):
        pheno_name = random.choice(list(PHENOTYPES.keys()))
        pheno = PHENOTYPES[pheno_name]
        
        c1, c2 = random.sample(pheno["conditions"], 2)
        s1, s2 = random.sample(pheno["symptoms"], 2)
        m1 = random.choice(pheno["meds"])
        
        # Get a symptom from another phenotype for negation
        other_pheno = PHENOTYPES[random.choice([p for p in PHENOTYPES if p != pheno_name])]
        s_neg = random.choice(other_pheno["symptoms"])
        
        text = pheno["template"].format(c1=c1, c2=c2, s1=s1, s2=s2, m1=m1, s_neg=s_neg)
        
        notes.append({
            "note_id": f"SYN-{1000 + i}",
            "text": text,
            "phenotype": pheno_name,
            "note_type": random.choice(TYPES),
            "patient": random.choice(PATIENTS)
        })
    return notes


if __name__ == "__main__":
    notes = generate_sample_notes(5)
    for n in notes:
        print(f"ID: {n['note_id']} | Phenotype: {n['phenotype']}")
        print(f"Text: {n['text']}\n")
