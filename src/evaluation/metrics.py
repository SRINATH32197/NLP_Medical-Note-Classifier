"""
ClinicalLens — Clinical NLP Evaluation Metrics
F1, Precision, Recall, AUC-ROC, Cohen's Kappa, and NER-specific metrics.
"""
from __future__ import annotations
import json
from dataclasses import dataclass, field
from typing import Optional
from loguru import logger

try:
    import numpy as np
    from sklearn.metrics import (
        f1_score, precision_score, recall_score,
        roc_auc_score, cohen_kappa_score,
        classification_report, confusion_matrix,
        average_precision_score,
    )
    from sklearn.preprocessing import label_binarize
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    logger.warning("scikit-learn not available. Metrics will be limited.")


@dataclass
class NERMetrics:
    """Metrics for NER evaluation (token-level and span-level)."""
    precision: float
    recall: float
    f1: float
    support: int
    per_entity_metrics: dict = field(default_factory=dict)


@dataclass
class ClassificationMetrics:
    """Metrics for note classification."""
    accuracy: float
    macro_f1: float
    weighted_f1: float
    macro_precision: float
    macro_recall: float
    auc_roc: Optional[float]
    cohens_kappa: float
    per_class_report: dict = field(default_factory=dict)
    confusion_matrix: list = field(default_factory=list)


class ClinicalMetricsEvaluator:
    """
    Comprehensive evaluation suite for clinical NLP models.
    Covers: NER entity-level F1, classification F1/AUC/Kappa, calibration.
    """

    # ─── Classification Metrics ─────────────────────────────────────────────────
    def evaluate_classifier(
        self,
        y_true: list,
        y_pred: list,
        y_prob: Optional[list] = None,
        labels: Optional[list[str]] = None,
    ) -> ClassificationMetrics:
        """
        Evaluate a multi-class classifier.

        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels
            y_prob: Predicted probabilities (for AUC-ROC)
            labels: Human-readable class names
        """
        if not SKLEARN_AVAILABLE:
            raise RuntimeError("scikit-learn required for evaluation.")

        y_true = list(y_true)
        y_pred = list(y_pred)
        unique_labels = sorted(set(y_true) | set(y_pred))

        # Core metrics
        accuracy = sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)
        macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
        macro_prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
        macro_rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
        kappa = cohen_kappa_score(y_true, y_pred)

        # AUC-ROC (multi-class OvR)
        auc = None
        if y_prob is not None and len(unique_labels) > 1:
            try:
                y_bin = label_binarize(y_true, classes=unique_labels)
                if y_bin.shape[1] == 1:
                    auc = roc_auc_score(y_true, [p[1] for p in y_prob])
                else:
                    auc = roc_auc_score(y_bin, y_prob, multi_class="ovr", average="macro")
                auc = round(auc, 4)
            except Exception as e:
                logger.warning(f"AUC-ROC computation failed: {e}")

        # Per-class report
        report = classification_report(
            y_true, y_pred,
            labels=unique_labels,
            target_names=labels or [str(l) for l in unique_labels],
            output_dict=True,
            zero_division=0,
        )

        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred, labels=unique_labels).tolist()

        logger.info(f"Classification Evaluation — Accuracy: {accuracy:.4f}, "
                    f"Macro F1: {macro_f1:.4f}, Kappa: {kappa:.4f}")

        return ClassificationMetrics(
            accuracy=round(accuracy, 4),
            macro_f1=round(macro_f1, 4),
            weighted_f1=round(weighted_f1, 4),
            macro_precision=round(macro_prec, 4),
            macro_recall=round(macro_rec, 4),
            auc_roc=auc,
            cohens_kappa=round(kappa, 4),
            per_class_report=report,
            confusion_matrix=cm,
        )

    # ─── NER Entity-Level Metrics ────────────────────────────────────────────────
    def evaluate_ner(
        self,
        true_entities: list[list[tuple]],
        pred_entities: list[list[tuple]],
    ) -> NERMetrics:
        """
        Evaluate NER at the span level.

        Args:
            true_entities: list of lists of (start, end, label) tuples (per note)
            pred_entities: list of lists of (start, end, label) tuples (per note)
        """
        if len(true_entities) != len(pred_entities):
            raise ValueError("true_entities and pred_entities must have equal length.")

        tp = fp = fn = 0
        per_label: dict[str, dict] = {}

        for true_spans, pred_spans in zip(true_entities, pred_entities):
            true_set = set(true_spans)
            pred_set = set(pred_spans)

            tp_spans = true_set & pred_set
            fp_spans = pred_set - true_set
            fn_spans = true_set - pred_set

            tp += len(tp_spans)
            fp += len(fp_spans)
            fn += len(fn_spans)

            # Per-label stats
            for _, _, label in tp_spans:
                per_label.setdefault(label, {"tp": 0, "fp": 0, "fn": 0})["tp"] += 1
            for _, _, label in fp_spans:
                per_label.setdefault(label, {"tp": 0, "fp": 0, "fn": 0})["fp"] += 1
            for _, _, label in fn_spans:
                per_label.setdefault(label, {"tp": 0, "fp": 0, "fn": 0})["fn"] += 1

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)
               if (precision + recall) > 0 else 0.0)

        # Per entity label metrics
        per_entity_metrics = {}
        for label, counts in per_label.items():
            lp = counts["tp"] / (counts["tp"] + counts["fp"]) if (counts["tp"] + counts["fp"]) > 0 else 0.0
            lr = counts["tp"] / (counts["tp"] + counts["fn"]) if (counts["tp"] + counts["fn"]) > 0 else 0.0
            lf = 2 * lp * lr / (lp + lr) if (lp + lr) > 0 else 0.0
            per_entity_metrics[label] = {
                "precision": round(lp, 4),
                "recall": round(lr, 4),
                "f1": round(lf, 4),
                "support": counts["tp"] + counts["fn"],
            }

        logger.info(f"NER Evaluation — P: {precision:.4f}, R: {recall:.4f}, F1: {f1:.4f}")

        return NERMetrics(
            precision=round(precision, 4),
            recall=round(recall, 4),
            f1=round(f1, 4),
            support=tp + fn,
            per_entity_metrics=per_entity_metrics,
        )

    # ─── Negation Metrics ────────────────────────────────────────────────────────
    def evaluate_negation(
        self,
        y_true_negated: list[bool],
        y_pred_negated: list[bool],
    ) -> dict:
        """Evaluate negation detection performance."""
        if not y_true_negated:
            return {}

        tp = sum(t and p for t, p in zip(y_true_negated, y_pred_negated))
        fp = sum(not t and p for t, p in zip(y_true_negated, y_pred_negated))
        tn = sum(not t and not p for t, p in zip(y_true_negated, y_pred_negated))
        fn = sum(t and not p for t, p in zip(y_true_negated, y_pred_negated))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        accuracy = (tp + tn) / len(y_true_negated)

        return {
            "negation_precision": round(precision, 4),
            "negation_recall": round(recall, 4),
            "negation_f1": round(f1, 4),
            "negation_accuracy": round(accuracy, 4),
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "true_negatives": tn,
        }

    # ─── Report Generation ────────────────────────────────────────────────────────
    def generate_report(
        self,
        classifier_metrics: Optional[ClassificationMetrics] = None,
        ner_metrics: Optional[NERMetrics] = None,
        negation_metrics: Optional[dict] = None,
        output_path: Optional[str] = None,
    ) -> dict:
        """Generate a comprehensive evaluation report."""
        report = {
            "classifier": None,
            "ner": None,
            "negation": None,
        }

        if classifier_metrics:
            report["classifier"] = {
                "accuracy": classifier_metrics.accuracy,
                "macro_f1": classifier_metrics.macro_f1,
                "weighted_f1": classifier_metrics.weighted_f1,
                "macro_precision": classifier_metrics.macro_precision,
                "macro_recall": classifier_metrics.macro_recall,
                "auc_roc": classifier_metrics.auc_roc,
                "cohens_kappa": classifier_metrics.cohens_kappa,
            }

        if ner_metrics:
            report["ner"] = {
                "precision": ner_metrics.precision,
                "recall": ner_metrics.recall,
                "f1": ner_metrics.f1,
                "per_entity": ner_metrics.per_entity_metrics,
            }

        if negation_metrics:
            report["negation"] = negation_metrics

        if output_path:
            with open(output_path, "w") as f:
                json.dump(report, f, indent=2)
            logger.info(f"Evaluation report saved to: {output_path}")

        return report
