
"""Evaluate six-class SER predictions from saved logits."""

import argparse
import json
from pathlib import Path
import numpy as np

from evaluation.classification_metrics import (
    classification_metrics,
    classification_confusion_matrix
)

from evaluation.calibration import (
    calibration_metrics,
    fit_temperature
)


def main():

    parser = argparse.ArgumentParser(
        description="Evaluate saved SER logits."
    )

    parser.add_argument("--logits", required=True)
    parser.add_argument("--labels", required=True)

    parser.add_argument(
        "--temperature",
        type=float,
        default=None
    )

    parser.add_argument(
        "--validation-logits",
        default=None
    )

    parser.add_argument(
        "--validation-labels",
        default=None
    )

    parser.add_argument(
        "--output",
        required=True
    )

    args = parser.parse_args()

    logits = np.load(
        args.logits, allow_pickle=False
    )

    labels = np.load(
        args.labels, allow_pickle=False
    )

    if bool(args.validation_logits) != bool(
        args.validation_labels
    ):
        parser.error(
            "Both validation files are required."
        )

    if (
        args.temperature is not None
        and args.validation_logits
    ):
        parser.error(
            "Specify either a temperature or validation files."
        )

    if args.validation_logits:

        val_logits = np.load(
            args.validation_logits,
            allow_pickle=False
        )

        val_labels = np.load(
            args.validation_labels,
            allow_pickle=False
        )

        temperature = fit_temperature(
            val_logits, val_labels
        )

        temperature_source = "validation_only"

    elif args.temperature is not None:

        temperature = args.temperature
        temperature_source = "user_supplied"

    else:

        temperature = 1.0
        temperature_source = "uncalibrated"

    if not np.isfinite(temperature) or temperature <= 0:
        parser.error("Temperature must be positive and finite.")

    result = {
        "samples": int(len(labels)),

        "classification":
            classification_metrics(logits, labels),

        "confusion_matrix":
            classification_confusion_matrix(
                logits, labels
            ).tolist(),

        "temperature": float(temperature),

        "temperature_source": temperature_source,

        "calibration_before":
            calibration_metrics(
                logits, labels, 1.0
            ),

        "calibration_after":
            calibration_metrics(
                logits, labels, temperature
            )
    }

    output = Path(args.output)

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8"
    )

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
