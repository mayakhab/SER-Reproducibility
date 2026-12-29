
"""Portable preprocessing recovered from historical SER code.

Training and MELD normalization epsilon values are
preserved separately for historical reproducibility.
"""

import numpy as np
import librosa
import soundfile as sf

SAMPLE_RATE = 16000
MAX_SAMPLES = 64000
N_MELS = 64
N_FFT = 1024
HOP_LENGTH = 256

TRAIN_EPS = 1e-8
MELD_EPS = 1e-6


def fix_length(audio):

    audio = np.asarray(
        audio, dtype=np.float32
    )

    audio = audio[:MAX_SAMPLES]

    if len(audio) < MAX_SAMPLES:

        audio = np.pad(
            audio,
            (0, MAX_SAMPLES - len(audio))
        )

    return audio.astype(np.float32)


def load_training_waveform(audio_path):

    audio, _ = librosa.load(
        str(audio_path),
        sr=SAMPLE_RATE,
        mono=True
    )

    return fix_length(audio)


def load_meld_waveform(audio_path):

    audio, sr = sf.read(
        str(audio_path),
        dtype="float32",
        always_2d=False
    )

    if audio.ndim == 2:

        audio = audio.mean(axis=1)

    if sr != SAMPLE_RATE:

        audio = librosa.resample(
            audio,
            orig_sr=sr,
            target_sr=SAMPLE_RATE
        )

    return fix_length(audio)


def waveform_to_logmel(audio, epsilon=TRAIN_EPS):

    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        fmin=0,
        power=2.0
    )

    logmel = librosa.power_to_db(
        mel,
        ref=np.max
    )

    normalized = (
        logmel - logmel.mean()
    ) / (logmel.std() + epsilon)

    return normalized.astype(np.float32)


def extract_training_logmel(audio_path):

    return waveform_to_logmel(
        load_training_waveform(audio_path),
        epsilon=TRAIN_EPS
    )


def extract_meld_logmel(audio_path):

    return waveform_to_logmel(
        load_meld_waveform(audio_path),
        epsilon=MELD_EPS
    )
