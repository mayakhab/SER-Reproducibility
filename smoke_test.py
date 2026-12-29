
"""Runtime smoke tests using synthetic inputs only."""

from pathlib import Path
import argparse
import json
import tempfile

import numpy as np
import torch
import soundfile as sf

from transformers import (
    Wav2Vec2Config,
    AutoModelForAudioClassification
)

from models.compact_models_set_b import (
    PaperCNN,
    PaperLSTM,
    PaperCNNLSTM,
    PaperTransformer
)

from preprocessing.preprocessing import (
    extract_training_logmel,
    extract_meld_logmel,
    load_training_waveform,
    load_meld_waveform
)

from evaluation.classification_metrics import (
    classification_metrics
)

from evaluation.calibration import (
    fit_temperature,
    calibration_metrics
)

from benchmarks.benchmark import benchmark


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu"
    )

    args = parser.parse_args()

    device = torch.device(args.device)

    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")

    torch.manual_seed(42)
    torch.set_num_threads(2)

    root = Path(__file__).resolve().parent

    results = {}

    # --------------------------------------------------------
    # Compact models
    # --------------------------------------------------------

    models = {
        "CNN": (PaperCNN, 93894),
        "LSTM": (PaperLSTM, 232198),
        "CNN-LSTM": (PaperCNNLSTM, 610630),
        "Transformer": (PaperTransformer, 274310)
    }

    x = torch.randn(
        1, 64, 251, device=device
    )

    for name, (cls, expected) in models.items():

        model = cls().to(device).eval()

        count = sum(
            p.numel()
            for p in model.parameters()
        )

        with torch.inference_mode():
            logits = model(x)

        assert count == expected
        assert logits.shape == (1, 6)
        assert torch.isfinite(logits).all()

        results[name] = {
            "parameters": count,
            "status": "PASS"
        }

        del model

    # --------------------------------------------------------
    # Wav2Vec2 architecture
    # --------------------------------------------------------

    config = Wav2Vec2Config.from_json_file(
        str(
            root / "models"
            / "wav2vec2_architecture_config.json"
        )
    )

    wav = AutoModelForAudioClassification.from_config(
        config,
        trust_remote_code=False
    ).to(device).eval()

    waveform = torch.randn(
        1, 64000, device=device
    )

    with torch.inference_mode():
        logits = wav(
            input_values=waveform
        ).logits

    assert logits.shape == (1, 6)
    assert torch.isfinite(logits).all()

    results["Wav2Vec2"] = {
        "parameters": sum(
            p.numel() for p in wav.parameters()
        ),
        "status": "PASS"
    }

    del wav

    # --------------------------------------------------------
    # Synthetic stereo audio at 48 kHz
    # --------------------------------------------------------

    with tempfile.TemporaryDirectory() as tmp:

        path = Path(tmp) / "synthetic.wav"

        sr = 48000
        t = np.arange(sr * 2) / sr

        audio = np.column_stack([
            0.1 * np.sin(2 * np.pi * 440 * t),
            0.1 * np.sin(2 * np.pi * 660 * t)
        ]).astype(np.float32)

        sf.write(path, audio, sr)

        for name, wave_loader, mel_loader in [
            (
                "Training_preprocessing",
                load_training_waveform,
                extract_training_logmel
            ),
            (
                "MELD_preprocessing",
                load_meld_waveform,
                extract_meld_logmel
            )
        ]:

            wave = wave_loader(path)
            feature = mel_loader(path)

            assert wave.shape == (64000,)
            assert feature.shape == (64, 251)

            assert np.isfinite(wave).all()
            assert np.isfinite(feature).all()

            # Check two seconds of audio followed
            # by two seconds of zero padding.

            assert np.allclose(
                wave[32000:], 0
            )

            assert np.std(wave[:32000]) > 0

            results[name] = {
                "status": "PASS"
            }

    # --------------------------------------------------------
    # Classification and calibration
    # --------------------------------------------------------

    labels = np.arange(
        6, dtype=np.int64
    )

    logits = np.eye(6) * 5.0

    scores = classification_metrics(
        logits, labels
    )

    assert all(
        np.isclose(v, 1.0)
        for v in scores.values()
    )

    results["Classification"] = {
        "status": "PASS"
    }

    temperature = fit_temperature(
        logits, labels
    )

    before = calibration_metrics(
        logits, labels, 1.0
    )

    after = calibration_metrics(
        logits, labels, temperature
    )

    assert temperature > 0

    assert after["NLL"] <= before["NLL"] + 1e-8

    results["Calibration"] = {
        "status": "PASS"
    }

    # --------------------------------------------------------
    # CPU or CUDA benchmark
    # --------------------------------------------------------

    model = torch.nn.Linear(
        64, 6
    ).to(device).eval()

    inputs = [
        torch.randn(1, 64, device=device)
        for _ in range(3)
    ]

    timing = benchmark(
        model,
        inputs,
        device=str(device),
        warmups=3,
        runs=10
    )

    assert len(
        timing["measurements_ms"]
    ) == 10

    assert np.isfinite(
        timing["measurements_ms"]
    ).all()

    results["Benchmark"] = {
        "status": "PASS",
        "device": str(device)
    }

    report = {
        "device": str(device),
        "synthetic_inputs_only": True,
        "historical_weights_loaded": False,
        "training_performed": False,
        "results": results
    }

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
