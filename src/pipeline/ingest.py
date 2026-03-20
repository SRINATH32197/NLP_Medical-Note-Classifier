"""
ClinicalLens — Data Ingestion Pipeline
Loads raw clinical notes from various sources (text files, CSV, JSON).
"""
import json
import csv
from pathlib import Path
from typing import Generator
from dataclasses import dataclass, field
from loguru import logger


@dataclass
class ClinicalNote:
    """Represents a single clinical note."""
    note_id: str
    text: str
    note_type: str = "unknown"         # discharge, radiology, physician, etc.
    patient_id: str = "UNKNOWN"
    visit_id: str = "UNKNOWN"
    date: str = ""
    metadata: dict = field(default_factory=dict)


class NoteIngester:
    """
    Ingests clinical notes from multiple source formats.
    Supports: plain text, CSV, JSON, MIMIC-III-style TSV.
    """

    def __init__(self, data_dir: str = "data/raw"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    # ─── Text Files ────────────────────────────────────────────────────────────
    def from_text_file(self, filepath: str) -> ClinicalNote:
        """Load a single text file as a clinical note."""
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"Note file not found: {filepath}")
        text = path.read_text(encoding="utf-8")
        note_id = path.stem
        logger.info(f"Loaded text note: {note_id} ({len(text)} chars)")
        return ClinicalNote(note_id=note_id, text=text)

    def from_text_directory(self, directory: str) -> Generator[ClinicalNote, None, None]:
        """Load all .txt files from a directory."""
        path = Path(directory)
        for i, txt_file in enumerate(sorted(path.glob("*.txt"))):
            yield self.from_text_file(str(txt_file))

    # ─── CSV Files ─────────────────────────────────────────────────────────────
    def from_csv(
        self,
        filepath: str,
        text_col: str = "text",
        id_col: str = "note_id",
        type_col: str = "note_type",
    ) -> Generator[ClinicalNote, None, None]:
        """Load clinical notes from a CSV file."""
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"CSV file not found: {filepath}")

        with open(path, encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader):
                text = row.get(text_col, "")
                if not text.strip():
                    continue
                note_id = row.get(id_col, f"note_{i:05d}")
                note_type = row.get(type_col, "unknown")
                yield ClinicalNote(
                    note_id=note_id,
                    text=text,
                    note_type=note_type,
                    patient_id=row.get("patient_id", "UNKNOWN"),
                    visit_id=row.get("visit_id", "UNKNOWN"),
                    date=row.get("date", ""),
                    metadata={k: v for k, v in row.items()
                              if k not in [text_col, id_col, type_col]},
                )
        logger.info(f"Loaded CSV notes from: {filepath}")

    # ─── JSON Files ────────────────────────────────────────────────────────────
    def from_json(self, filepath: str) -> Generator[ClinicalNote, None, None]:
        """Load clinical notes from a JSON file (list of objects)."""
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"JSON file not found: {filepath}")

        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, list):
            data = [data]

        for item in data:
            yield ClinicalNote(
                note_id=item.get("note_id", item.get("id", "unknown")),
                text=item.get("text", item.get("content", "")),
                note_type=item.get("note_type", "unknown"),
                patient_id=item.get("patient_id", "UNKNOWN"),
                visit_id=item.get("visit_id", "UNKNOWN"),
                date=item.get("date", ""),
                metadata=item.get("metadata", {}),
            )
        logger.info(f"Loaded JSON notes from: {filepath}")

    # ─── MIMIC-III style ───────────────────────────────────────────────────────
    def from_mimic_noteevents(self, filepath: str) -> Generator[ClinicalNote, None, None]:
        """
        Load notes from MIMIC-III NOTEEVENTS.csv format.
        Columns: ROW_ID, SUBJECT_ID, HADM_ID, CHARTDATE, CATEGORY, TEXT, ...
        """
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"MIMIC NOTEEVENTS file not found: {filepath}")

        with open(path, encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                text = row.get("TEXT", "")
                if not text.strip():
                    continue
                yield ClinicalNote(
                    note_id=row.get("ROW_ID", "unknown"),
                    text=text,
                    note_type=row.get("CATEGORY", "unknown").lower(),
                    patient_id=row.get("SUBJECT_ID", "UNKNOWN"),
                    visit_id=row.get("HADM_ID", "UNKNOWN"),
                    date=row.get("CHARTDATE", ""),
                )
        logger.info(f"Loaded MIMIC-III NOTEEVENTS from: {filepath}")

    # ─── Raw text (direct input) ───────────────────────────────────────────────
    @staticmethod
    def from_raw_text(text: str, note_id: str = "direct_input", note_type: str = "unknown") -> ClinicalNote:
        """Create a ClinicalNote from raw text string (for API / dashboard use)."""
        if not text.strip():
            raise ValueError("Clinical note text cannot be empty.")
        return ClinicalNote(note_id=note_id, text=text.strip(), note_type=note_type)
