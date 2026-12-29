
"""Validation-based temperature scaling for six-class SER."""

import numpy as np

from scipy.special import softmax, logsumexp
from scipy.optimize import minimize_scalar


def validate_inputs(logits, labels):

    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels)

    if logits.ndim != 2 or logits.shape[1] != 6:
        raise ValueError("Expected N x 6 logits")

    if labels.shape != (len(logits),):
        raise ValueError("Invalid label shape")

    if len(labels) == 0:
        raise ValueError("Empty evaluation dataset")

    if not np.isfinite(logits).all():
        raise ValueError("Non-finite logits")

    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("Labels must be integers")

    if not np.isin(labels, np.arange(6)).all():
        raise ValueError("Invalid class labels")

    return logits, labels


def nll_from_logits(logits, labels, temperature=1.0):

    logits, labels = validate_inputs(logits, labels)

    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive")

    scaled = logits / float(temperature)

    log_probs = scaled - logsumexp(
        scaled, axis=1, keepdims=True
    )

    return float(
        -log_probs[np.arange(len(labels)), labels].mean()
    )


def ece_score(labels, probs, n_bins=15):

    confidence = probs.max(axis=1)
    predictions = probs.argmax(axis=1)

    correct = (
        predictions == labels
    ).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0

    for b in range(n_bins):

        if b == n_bins - 1:

            mask = (
                (confidence >= edges[b])
                & (confidence <= edges[b + 1])
            )

        else:

            mask = (
                (confidence >= edges[b])
                & (confidence < edges[b + 1])
            )

        if np.any(mask):

            ece += mask.mean() * abs(
                correct[mask].mean()
                - confidence[mask].mean()
            )

    return float(ece)


def calibration_metrics(logits, labels, temperature=1.0):

    logits, labels = validate_inputs(logits, labels)

    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive")

    probs = softmax(
        logits / float(temperature),
        axis=1
    )

    one_hot = np.eye(6, dtype=np.float64)[labels]

    return {
        "NLL": nll_from_logits(
            logits, labels, temperature
        ),

        "Brier": float(
            np.mean(
                np.sum((probs - one_hot) ** 2, axis=1)
            )
        ),

        "ECE": ece_score(
            labels, probs, n_bins=15
        )
    }


def fit_temperature(validation_logits, validation_labels):

    logits, labels = validate_inputs(
        validation_logits,
        validation_labels
    )

    result = minimize_scalar(
        lambda log_t: nll_from_logits(
            logits,
            labels,
            temperature=np.exp(log_t)
        ),
        bounds=(np.log(0.05), np.log(10.0)),
        method="bounded",
        options={"xatol": 1e-5}
    )

    if not result.success:
        raise RuntimeError("Temperature optimization failed")

    return float(np.exp(result.x))
