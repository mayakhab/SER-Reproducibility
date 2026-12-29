
import numpy as np
import librosa
import pandas as pd
from pathlib import Path

BASE = Path("./workspace/SER_REVISION")
df = pd.read_csv(BASE / "splits/master_split_clean.csv")

SR = 16000
DURATION = 4
TARGET_LENGTH = SR * DURATION

N_MELS = 64
N_FFT = 1024
HOP_LENGTH = 256

def load_audio(path):
    y, sr = librosa.load(
        str(path),
        sr=SR,
        mono=True
    )

    # Same fixed-length convention: trim or pad from start
    if len(y) > TARGET_LENGTH:
        y = y[:TARGET_LENGTH]
    else:
        y = np.pad(
            y,
            (0, TARGET_LENGTH - len(y))
        )

    return y.astype(np.float32)

def create_logmel(y):
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=SR,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        power=2.0
    )

    logmel = librosa.power_to_db(
        mel,
        ref=np.max
    )

    logmel = (
        logmel - logmel.mean()
    ) / (logmel.std() + 1e-8)

    return logmel.astype(np.float32)

sample = df.iloc[0]

audio = load_audio(sample["path"])
logmel = create_logmel(audio)

print("Sample:", Path(sample["path"]).name)
print("Emotion:", sample["emotion"])
print("Waveform shape:", audio.shape)
print("Log-Mel shape:", logmel.shape)
print("Waveform finite:", np.isfinite(audio).all())
print("Log-Mel finite:", np.isfinite(logmel).all())

assert audio.shape == (64000,)
assert logmel.shape == (64, 251)
assert np.isfinite(logmel).all()

print("\nPREPROCESSING SHAPE CHECK PASSED")
