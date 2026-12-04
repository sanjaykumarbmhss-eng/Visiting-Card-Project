"""Custom scikit-learn visiting card line classifier using char TF-IDF + layout/context features."""

from __future__ import annotations

import logging
import os
import re
import threading
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

ML_LABELS: tuple[str, ...] = (
    "company_name",
    "contact_person",
    "phone",
    "secondary_phone",
    "email",
    "gst",
    "address",
    "supplier_type",
    "other",
)

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / ".ml_models" / "field_classifier.joblib"

_COMPANY_KW_RE = re.compile(
    r"\b(?:pvt|ltd|limited|llp|inc|llc|enterprises?|traders|trading|industries|industrial|solutions|technologies|technology|systems|services|associates|corp(?:oration)?|agenc(?:y|ies)|exports?|imports?|impex|suppliers?|distributors?|hardware|electricals?|electronics?|hydraulics?|pneumatics?|bearings?|steels?|metals?|polymers?|plastics?|chemicals?|packaging|works|engineering|engineers|controls|machinery|mart|stores|farms?)\b",
    re.IGNORECASE,
)
_DESIGNATION_KW_RE = re.compile(
    r"\b(?:managing\s+director|director|ceo|cto|cfo|coo|founder|proprietor|partner|president|vice\s+president|vp|manager|head|lead|executive|officer|engineer|consultant|sales)\b",
    re.IGNORECASE,
)
_ADDRESS_KW_RE = re.compile(
    r"\b(?:road|rd|street|st|nagar|colony|plot|floor|flr|block|sector|phase|cross|main|layout|complex|tower|plaza|building|bldg|marg|chowk|area|estate|midc|gidc|opp|near|behind|pin|lane|avenue|park|village|taluk|door|no\.|industrial)\b",
    re.IGNORECASE,
)
_SUPPLIER_KW_RE = re.compile(
    r"\b(?:motor|motors|pump|pumps|valve|valves|bearing|bearings|gearbox|cable|cables|wire|wires|welding|hydraulic|pneumatic|sensor|ppe|safety|tools|hardware|spare|spares|automation|deals\s+in|suppliers\s+of|manufacturer|wholesale|retail)\b",
    re.IGNORECASE,
)
_SLOGAN_KW_RE = re.compile(
    r"\b(?:thank\s*you|thanks|visit\s+again|welcome|quality\s+is|best\s+price|customer\s+satisfaction|healthy\s+life)\b",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}")
_GST_RE = re.compile(r"\b[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b")
_PHONE_RE = re.compile(r"(?:\+?\d[\d\s\-().]{6,16}\d)")
_PIN_RE = re.compile(r"(?<!\d)[1-9][0-9]{5}(?!\d)")


def _line_context_vector(
    text: str,
    rel_top: float,
    rel_height: float,
    line_idx: int,
    total_lines: int,
    prev_text: str = "",
    next_text: str = "",
) -> list[float]:
    """Build numeric layout, orthographic, and neighbouring-line context features."""
    clean = text.strip()
    n_chars = max(1, len(clean))
    words = clean.split()
    n_words = len(words)
    digits = sum(1 for ch in clean if ch.isdigit())
    uppers = sum(1 for ch in clean if ch.isupper())
    alphas = sum(1 for ch in clean if ch.isalpha())
    title_words = sum(1 for w in words if w and w[0].isupper())

    has_at = 1.0 if _EMAIL_RE.search(clean) or "@" in clean else 0.0
    has_gst = 1.0 if (_GST_RE.search(clean.upper().replace(" ", "")) or "gst" in clean.lower()) else 0.0
    has_phone = 1.0 if _PHONE_RE.search(clean) else 0.0
    has_pin = 1.0 if _PIN_RE.search(clean) else 0.0
    has_comp = 1.0 if _COMPANY_KW_RE.search(clean) else 0.0
    has_desig = 1.0 if _DESIGNATION_KW_RE.search(clean) else 0.0
    has_addr = 1.0 if _ADDRESS_KW_RE.search(clean) else 0.0
    has_supp = 1.0 if _SUPPLIER_KW_RE.search(clean) else 0.0
    has_slogan = 1.0 if _SLOGAN_KW_RE.search(clean) else 0.0

    # Neighbouring line context (crucial for distinguishing company_name vs contact_person)
    prev_has_comp = 1.0 if _COMPANY_KW_RE.search(prev_text) else 0.0
    next_has_desig = 1.0 if _DESIGNATION_KW_RE.search(next_text) else 0.0
    prev_has_phone = 1.0 if _PHONE_RE.search(prev_text) else 0.0

    return [
        float(rel_top),
        float(rel_height),
        float(line_idx) / float(max(1, total_lines - 1)),
        min(1.0, n_words / 10.0),
        min(1.0, n_chars / 60.0),
        digits / float(n_chars),
        uppers / float(max(1, alphas)),
        title_words / float(max(1, n_words)),
        has_at,
        has_gst,
        has_phone,
        has_pin,
        has_comp,
        has_desig,
        has_addr,
        has_supp,
        has_slogan,
        prev_has_comp,
        next_has_desig,
        prev_has_phone,
    ]


class FieldClassifier:
    """Hybrid TF-IDF character n-gram + layout/context LogisticRegression field classifier."""

    _instance: "FieldClassifier | None" = None
    _lock = threading.Lock()

    def __init__(self, bundle: dict[str, Any] | None = None) -> None:
        self.bundle = bundle

    @classmethod
    def get_instance(cls, model_path: Path | str | None = None) -> "FieldClassifier":
        path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        if cls._instance is not None and cls._instance.bundle is not None:
            return cls._instance
        with cls._lock:
            if cls._instance is not None and cls._instance.bundle is not None:
                return cls._instance
            if path.is_file():
                try:
                    bundle = joblib.load(path)
                    cls._instance = cls(bundle)
                    logger.info("Loaded custom ML field classifier from %s", path)
                    return cls._instance
                except Exception as exc:
                    logger.warning("Failed to load ML field classifier from %s: %s", path, exc)
            cls._instance = cls(None)
            return cls._instance

    @classmethod
    def reset_cache(cls) -> None:
        with cls._lock:
            cls._instance = None

    def is_ready(self) -> bool:
        return self.bundle is not None

    def predict_lines(self, lines: list[Any]) -> list[dict[str, Any]]:
        """Predict ML label and probability for each OCRLine in a card."""
        if not lines:
            return []
        if not self.is_ready():
            return [{"ml_label": "other", "ml_confidence": 0.0, "ml_probs": {}} for _ in lines]

        vec: TfidfVectorizer = self.bundle["vectorizer"]
        scaler: StandardScaler = self.bundle["scaler"]
        clf: LogisticRegression = self.bundle["classifier"]

        max_top = max((float(getattr(l, "top", 0.0)) for l in lines), default=1.0) or 1.0
        max_h = max((float(getattr(l, "height", 1.0)) for l in lines), default=1.0) or 1.0
        total = len(lines)

        texts: list[str] = []
        ctx_rows: list[list[float]] = []
        for idx, ln in enumerate(lines):
            txt = str(getattr(ln, "text", "")).strip()
            texts.append(txt.lower())
            prev_t = str(getattr(lines[idx - 1], "text", "")) if idx > 0 else ""
            next_t = str(getattr(lines[idx + 1], "text", "")) if idx + 1 < total else ""
            rel_top = float(getattr(ln, "top", 0.0)) / max_top if max_top > 0 else 0.0
            rel_h = float(getattr(ln, "height", 1.0)) / max_h if max_h > 0 else 0.0
            ctx_rows.append(_line_context_vector(txt, rel_top, rel_h, idx, total, prev_t, next_t))

        x_tfidf = vec.transform(texts)
        x_ctx = csr_matrix(scaler.transform(np.array(ctx_rows, dtype=np.float64)))
        x_all = hstack([x_tfidf, x_ctx], format="csr")

        probs = clf.predict_proba(x_all)
        classes = list(clf.classes_)

        results: list[dict[str, Any]] = []
        for row in probs:
            best_idx = int(np.argmax(row))
            label = str(classes[best_idx])
            conf = round(float(row[best_idx]), 3)
            prob_map = {str(classes[i]): round(float(row[i]), 3) for i in range(len(classes))}
            results.append(
                {
                    "ml_label": label,
                    "ml_confidence": conf,
                    "ml_probs": prob_map,
                }
            )
        return results


def _build_feature_matrix(
    samples: list[dict[str, Any]],
    vectorizer: TfidfVectorizer | None = None,
    scaler: StandardScaler | None = None,
    fit: bool = False,
) -> tuple[csr_matrix, np.ndarray, TfidfVectorizer, StandardScaler]:
    texts = [str(s["text"]).strip().lower() for s in samples]
    ctx_rows = [
        _line_context_vector(
            text=str(s["text"]),
            rel_top=float(s.get("rel_top", 0.5)),
            rel_height=float(s.get("rel_height", 0.5)),
            line_idx=int(s.get("line_idx", 0)),
            total_lines=int(s.get("total_lines", 1)),
            prev_text=str(s.get("prev_text", "")),
            next_text=str(s.get("next_text", "")),
        )
        for s in samples
    ]
    ctx_arr = np.array(ctx_rows, dtype=np.float64)

    if fit or vectorizer is None or scaler is None:
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=3500)
        scaler = StandardScaler()
        x_tfidf = vectorizer.fit_transform(texts)
        x_ctx = csr_matrix(scaler.fit_transform(ctx_arr))
    else:
        x_tfidf = vectorizer.transform(texts)
        x_ctx = csr_matrix(scaler.transform(ctx_arr))

    y = np.array([str(s["label"]) for s in samples])
    return hstack([x_tfidf, x_ctx], format="csr"), y, vectorizer, scaler


def train_field_classifier(
    samples: list[dict[str, Any]],
    model_path: Path | str | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train LogisticRegression field classifier with grouped train/val/test split by card_id."""
    if len(samples) < 20:
        raise ValueError("Need at least 20 labeled line samples to train the field classifier.")

    groups = np.array([str(s["card_id"]) for s in samples])
    unique_cards = len(set(groups))
    if unique_cards < 5:
        raise ValueError("Need at least 5 distinct card_id groups for grouped splitting.")

    # Split 80% train_val / 20% test grouped by card_id
    gss_test = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=random_state)
    train_val_idx, test_idx = next(gss_test.split(samples, groups=groups))

    train_val_samples = [samples[i] for i in train_val_idx]
    test_samples = [samples[i] for i in test_idx]

    # Split train_val into 80% train / 20% val grouped by card_id
    tv_groups = np.array([str(s["card_id"]) for s in train_val_samples])
    gss_val = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=random_state)
    tr_rel, val_rel = next(gss_val.split(train_val_samples, groups=tv_groups))

    train_samples = [train_val_samples[i] for i in tr_rel]
    val_samples = [train_val_samples[i] for i in val_rel]

    x_train, y_train, vec, scaler = _build_feature_matrix(train_samples, fit=True)
    x_val, y_val, _, _ = _build_feature_matrix(val_samples, vec, scaler, fit=False)

    best_c = 2.0
    best_val_acc = -1.0
    for c_val in (0.5, 1.0, 2.0, 4.0):
        candidate = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            C=c_val,
            random_state=random_state,
        )
        candidate.fit(x_train, y_train)
        val_acc = float(accuracy_score(y_val, candidate.predict(x_val)))
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_c = c_val

    # Refit final model on full train_val with best C, evaluate on held-out test set
    x_tv, y_tv, vec_final, scaler_final = _build_feature_matrix(train_val_samples, fit=True)
    x_test, y_test, _, _ = _build_feature_matrix(test_samples, vec_final, scaler_final, fit=False)

    clf_final = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        C=best_c,
        random_state=random_state,
    )
    clf_final.fit(x_tv, y_tv)
    y_pred = clf_final.predict(x_test)

    test_acc = float(accuracy_score(y_test, y_pred))
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

    out_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "vectorizer": vec_final,
        "scaler": scaler_final,
        "classifier": clf_final,
        "best_c": best_c,
        "val_accuracy": round(best_val_acc, 4),
        "test_accuracy": round(test_acc, 4),
        "test_f1_weighted": round(float(f1), 4),
    }
    joblib.dump(bundle, out_path)
    FieldClassifier.reset_cache()

    return {
        "model_path": str(out_path),
        "total_samples": len(samples),
        "unique_cards": unique_cards,
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "test_samples": len(test_samples),
        "best_c": best_c,
        "val_accuracy": round(best_val_acc, 4),
        "test_accuracy": round(test_acc, 4),
        "test_precision_weighted": round(float(prec), 4),
        "test_recall_weighted": round(float(rec), 4),
        "test_f1_weighted": round(float(f1), 4),
        "per_class": report,
    }


def evaluate_field_classifier(
    samples: list[dict[str, Any]],
    model_path: Path | str | None = None,
) -> dict[str, Any]:
    """Evaluate a saved field classifier on labeled samples."""
    path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Trained model not found at {path}. Run scripts/train_ml_model.py first.")
    bundle = joblib.load(path)
    x_eval, y_true, _, _ = _build_feature_matrix(
        samples, bundle["vectorizer"], bundle["scaler"], fit=False
    )
    y_pred = bundle["classifier"].predict(x_eval)
    acc = float(accuracy_score(y_true, y_pred))
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    return {
        "samples": len(samples),
        "accuracy": round(acc, 4),
        "precision_weighted": round(float(prec), 4),
        "recall_weighted": round(float(rec), 4),
        "f1_weighted": round(float(f1), 4),
        "per_class": report,
    }
