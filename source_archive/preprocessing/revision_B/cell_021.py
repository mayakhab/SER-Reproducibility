
import pandas as pd
import numpy as np
import librosa
from pathlib import Path

BASE = Path("./workspace/revision")
master = pd.read_csv(BASE / "splits/master_split_clean.csv")

SAMPLE_RATE = 16000
DURATION = 4.0
MAX_SAMPLES = int(SAMPLE_RATE * DURATION)

N_MELS = 64
N_FFT = 1024
HOP_LENGTH = 256

def load_ser_waveform(audio_path):
    audio, _ = librosa.load(
        str(audio_path),
        sr=SAMPLE_RATE,
        mono=True
    )

    if len(audio) > MAX_SAMPLES:
        audio = audio[:MAX_SAMPLES]
    elif len(audio) < MAX_SAMPLES:
        audio = np.pad(
            audio, (0, MAX_SAMPLES - len(audio))
        )

    return audio.astype(np.float32)

def extract_logmel(audio_path):
    audio = load_ser_waveform(audio_path)

    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        power=2.0
    )

    logmel = librosa.power_to_db(
        mel, ref=np.max
    )

    mean = logmel.mean()
    std = logmel.std() + 1e-8

    logmel = (logmel - mean) / std

    return logmel.astype(np.float32)

sample = master.iloc[0]

waveform = load_ser_waveform(sample["path"])
logmel = extract_logmel(sample["path"])

print("Sample:", sample["filename"])
print("Waveform shape:", waveform.shape)
print("Log-Mel shape:", logmel.shape)
print("Mean:", round(float(logmel.mean()), 6))
print("Std:", round(float(logmel.std()), 6))

assert waveform.shape == (64000,)
assert logmel.shape == (64, 251)
assert np.isfinite(logmel).all()

print("ORIGINAL PREPROCESSING VERIFIED")
