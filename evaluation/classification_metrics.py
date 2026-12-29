
"""Six-class speech emotion recognition metrics."""

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix
)

LABELS = [
    "angry", "disgust", "fear",
    "happy", "neutral", "sad"
]


def validate_logits(logits, labels):

    logits = np.asarray(logits)
    labels = np.asarray(labels)

    if logits.ndim != 2 or logits.shape[1] != 6:
        raise ValueError("Expected logits with shape N x 6")

    if labels.ndim != 1:
        raise ValueError("Expected one-dimensional labels")

    if len(logits) != len(labels) or len(labels) == 0:
        raise ValueError("Invalid sample count")

    if not np.isfinite(logits).all():
        raise ValueError("Non-finite logits")

    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("Labels must be integers")

    if not np.isin(labels, np.arange(6)).all():
        raise ValueError("Invalid class labels")

    return logits, labels


def classification_metrics(logits, labels):

    logits, labels = validate_logits(logits, labels)

    predictions = logits.argmax(axis=1)

    return {
        "Accuracy": float(
            accuracy_score(labels, predictions)
        ),

        "Macro_F1": float(
            f1_score(
                labels,
                predictions,
                labels=np.arange(6),
                average="macro",
                zero_division=0
            )
        ),

        "Balanced_Accuracy": float(
            balanced_accuracy_score(
                labels,
                predictions
            )
        )
    }


def classification_confusion_matrix(logits, labels):

    logits, labels = validate_logits(logits, labels)

    return confusion_matrix(
        labels,
        logits.argmax(axis=1),
        labels=np.arange(6)
    )
