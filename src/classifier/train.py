"""
ClinicalLens — Classifier Training Pipeline
Fine-tunes ClinicalBERT on ICD-10 chapter classification.
Integrates with MLflow for experiment tracking.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
from typing import Optional
from loguru import logger

try:
    import torch
    from torch.utils.data import Dataset, DataLoader
    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification,
        TrainingArguments,
        Trainer,
        EarlyStoppingCallback,
    )
    from datasets import Dataset as HFDataset
    import numpy as np
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder
    TRAIN_AVAILABLE = True
except ImportError:
    TRAIN_AVAILABLE = False
    logger.warning("Training dependencies not available.")

try:
    import mlflow
    import mlflow.pytorch
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False


def compute_metrics(eval_pred):
    """Compute F1 and accuracy for Trainer."""
    from sklearn.metrics import f1_score, accuracy_score
    logits, labels = eval_pred
    predictions = logits.argmax(axis=-1)
    f1 = f1_score(labels, predictions, average="weighted", zero_division=0)
    acc = accuracy_score(labels, predictions)
    return {"f1": f1, "accuracy": acc}


class ClinicalNoteDataset(Dataset):
    """PyTorch Dataset for clinical note classification."""

    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_length: int = 512):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding="max_length",
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item

    def __len__(self):
        return len(self.labels)


class ClassifierTrainer:
    """
    Fine-tunes a pre-trained transformer model on clinical note classification.
    Supports: ClinicalBERT, BioBERT, RoBERTa.
    """

    def __init__(
        self,
        model_name: str = "emilyalsentzer/Bio_ClinicalBERT",
        output_dir: str = "./models/classifier",
        num_labels: int = 20,
        max_length: int = 512,
        batch_size: int = 8,
        learning_rate: float = 2e-5,
        num_epochs: int = 5,
        warmup_ratio: float = 0.1,
        weight_decay: float = 0.01,
        use_gpu: bool = False,
        mlflow_experiment: str = "clinicallens",
    ):
        self.model_name = model_name
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.num_labels = num_labels
        self.max_length = max_length
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.num_epochs = num_epochs
        self.warmup_ratio = warmup_ratio
        self.weight_decay = weight_decay
        self.device = "cuda" if (use_gpu and torch.cuda.is_available()) else "cpu"
        self.mlflow_experiment = mlflow_experiment
        self.label_encoder = LabelEncoder() if TRAIN_AVAILABLE else None

    def prepare_data(
        self,
        texts: list[str],
        labels: list[str],
        test_size: float = 0.2,
        val_size: float = 0.1,
    ) -> tuple[HFDataset, HFDataset, HFDataset]:
        """Prepare train/val/test splits."""
        if not TRAIN_AVAILABLE:
            raise RuntimeError("Training dependencies not installed.")

        encoded_labels = self.label_encoder.fit_transform(labels)

        # Split
        X_train, X_test, y_train, y_test = train_test_split(
            texts, encoded_labels, test_size=test_size, stratify=encoded_labels, random_state=42
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=val_size / (1 - test_size),
            stratify=y_train, random_state=42
        )

        train_ds = HFDataset.from_dict({"text": X_train, "label": y_train.tolist()})
        val_ds = HFDataset.from_dict({"text": X_val, "label": y_val.tolist()})
        test_ds = HFDataset.from_dict({"text": X_test, "label": y_test.tolist()})

        logger.info(f"Data split — Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
        return train_ds, val_ds, test_ds

    def train(
        self,
        train_dataset: HFDataset,
        val_dataset: HFDataset,
        resume_from: Optional[str] = None,
    ) -> str:
        """Fine-tune the model."""
        if not TRAIN_AVAILABLE:
            raise RuntimeError("Training dependencies not installed.")

        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=self.num_labels,
            ignore_mismatched_sizes=True,
        )

        def tokenize_fn(batch):
            return tokenizer(batch["text"], truncation=True, max_length=self.max_length,
                             padding="max_length")

        train_dataset = train_dataset.map(tokenize_fn, batched=True)
        val_dataset = val_dataset.map(tokenize_fn, batched=True)
        train_dataset.set_format("torch", columns=["input_ids", "attention_mask", "label"])
        val_dataset.set_format("torch", columns=["input_ids", "attention_mask", "label"])

        training_args = TrainingArguments(
            output_dir=str(self.output_dir),
            num_train_epochs=self.num_epochs,
            per_device_train_batch_size=self.batch_size,
            per_device_eval_batch_size=self.batch_size * 2,
            learning_rate=self.learning_rate,
            warmup_ratio=self.warmup_ratio,
            weight_decay=self.weight_decay,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            greater_is_better=True,
            logging_dir=str(self.output_dir / "logs"),
            logging_steps=10,
            report_to=["mlflow"] if MLFLOW_AVAILABLE else [],
            run_name="clinicallens_classifier",
            fp16=torch.cuda.is_available(),
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            compute_metrics=compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
        )

        # MLflow tracking
        if MLFLOW_AVAILABLE:
            mlflow.set_experiment(self.mlflow_experiment)
            with mlflow.start_run(run_name="clinicallens_classifier"):
                mlflow.log_params({
                    "model": self.model_name,
                    "num_labels": self.num_labels,
                    "lr": self.learning_rate,
                    "epochs": self.num_epochs,
                    "batch_size": self.batch_size,
                })
                trainer.train(resume_from_checkpoint=resume_from)
                metrics = trainer.evaluate()
                mlflow.log_metrics(metrics)
                mlflow.pytorch.log_model(model, "model")
        else:
            trainer.train(resume_from_checkpoint=resume_from)

        # Save model and tokenizer
        model.save_pretrained(str(self.output_dir))
        tokenizer.save_pretrained(str(self.output_dir))

        # Save label encoder
        label_map = {str(i): cls for i, cls in enumerate(self.label_encoder.classes_)}
        with open(self.output_dir / "label_map.json", "w") as f:
            json.dump(label_map, f, indent=2)

        logger.info(f"Model saved to: {self.output_dir}")
        return str(self.output_dir)
