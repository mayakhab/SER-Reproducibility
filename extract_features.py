
"""Extract waveform and log-Mel features from local audio."""

import argparse
from pathlib import Path
import numpy as np

from preprocessing.preprocessing import (
    load_training_waveform,
    load_meld_waveform,
    waveform_to_logmel,
    TRAIN_EPS,
    MELD_EPS
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--audio",
        required=True
    )

    parser.add_argument(
        "--mode",
        choices=["training", "meld"],
        default="training"
    )

    parser.add_argument(
        "--output",
        required=True
    )

    args = parser.parse_args()

    if args.mode == "training":

        waveform = load_training_waveform(
            args.audio
        )

        epsilon = TRAIN_EPS

    else:

        waveform = load_meld_waveform(
            args.audio
        )

        epsilon = MELD_EPS

    feature = waveform_to_logmel(
        waveform,
        epsilon=epsilon
    )

    assert waveform.shape == (64000,)
    assert feature.shape == (64, 251)

    assert np.isfinite(waveform).all()
    assert np.isfinite(feature).all()

    output = Path(args.output)

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    np.savez_compressed(
        output,
        waveform=waveform,
        logmel=feature
    )

    print("Waveform:", waveform.shape)
    print("Log-Mel:", feature.shape)


if __name__ == "__main__":
    main()
