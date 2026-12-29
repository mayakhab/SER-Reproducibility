
# ============================================================
# SER MAJOR REVISION — R2-6
# CPU MODEL-ONLY AND END-TO-END LATENCY
# CNN / LSTM / CNN-LSTM / TRANSFORMER
# Seed 42 checkpoints
# 20 warm-ups, 100 timed runs, batch size 1
# ============================================================

import os
import gc
import time
import math
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import librosa
import soundfile as sf

import torch
import torch.nn as nn

pass  # Historical Colab mount omitted.

# ============================================================
# 1. DRIVE AND CPU CONFIGURATION
# ============================================================

MOUNT = "./workspace"

if not os.path.ismount(MOUNT):
    pass  # Historical Colab mount omitted.

BASE = Path(MOUNT) / "revision"

OUT = BASE / "latency_r2_6"
OUT.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")
CPU_CORES = os.cpu_count() or 1
NUM_THREADS = min(4, CPU_CORES)

torch.set_num_threads(NUM_THREADS)
torch.set_num_interop_threads(1) if not torch.jit.is_scripting() and torch.get_num_interop_threads() != 1 else None

BATCH_SIZE = 1
WARMUPS = 20
RUNS = 100

print("Device:", DEVICE)
print("CPU logical cores:", CPU_CORES)
print("PyTorch threads:", torch.get_num_threads())
print("Warmups:", WARMUPS)
print("Timed runs:", RUNS)

# ============================================================
# 2. ORIGINAL CNN
# ============================================================

class PaperCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU()
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, 6)
        )

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)

# ============================================================
# 3. ORIGINAL LSTM
# ============================================================

class PaperLSTM(nn.Module):

    def __init__(self):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=128,
            num_layers=2,
            batch_first=True
        )

        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(128, 6)
        )

    def forward(self, x):
        x = x.transpose(1, 2)
        x, _ = self.lstm(x)
        x = x.mean(dim=1)
        return self.classifier(x)

# ============================================================
# 4. ORIGINAL CNN-LSTM
# ============================================================

class PaperCNNLSTM(nn.Module):

    def __init__(self):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.lstm = nn.LSTM(
            input_size=1024,
            hidden_size=128,
            num_layers=1,
            batch_first=True
        )

        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(128, 6)
        )

    def forward(self, x):

        x = x.unsqueeze(1)
        x = self.cnn(x)

        # [B,64,16,62] -> [B,62,1024]
        x = x.permute(0, 3, 1, 2).contiguous()
        x = x.reshape(x.shape[0], x.shape[1], -1)

        x, _ = self.lstm(x)
        x = x.mean(dim=1)

        return self.classifier(x)

# ============================================================
# 5. ORIGINAL TRANSFORMER
# ============================================================

class PaperPositionalEncoding(nn.Module):

    def __init__(self, d_model=128, max_len=1000):
        super().__init__()

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2)
            * (-math.log(10000.0) / d_model)
        )

        pe = torch.zeros(max_len, d_model)

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

class PaperTransformer(nn.Module):

    def __init__(self, max_len=1000):
        super().__init__()

        self.input_projection = nn.Linear(64, 128)

        self.positional_encoding = PaperPositionalEncoding(
            128, max_len
        )

        layer = nn.TransformerEncoderLayer(
            d_model=128,
            nhead=4,
            dim_feedforward=256,
            dropout=0.3,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        self.transformer = nn.TransformerEncoder(
            layer, num_layers=2
        )

        self.norm = nn.LayerNorm(128)

        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(128, 6)
        )

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.input_projection(x)
        x = self.positional_encoding(x)
        x = self.transformer(x)
        x = self.norm(x)
        x = x.mean(dim=1)
        return self.classifier(x)

# ============================================================
# 6. CHECKPOINT PATHS AND MODEL LOADING
# ============================================================

MODEL_CONFIGS = {
    "CNN": (
        PaperCNN,
        BASE / "cnn_revision_results/seed42/cnn_5402_seed42.pt",
        93894
    ),
    "LSTM": (
        PaperLSTM,
        BASE / "lstm_paper_architecture_results/seed42/lstm_5402_seed42.pt",
        232198
    ),
    "CNN-LSTM": (
        PaperCNNLSTM,
        BASE / "cnnlstm_paper_architecture_results/seed42/cnnlstm_5402_seed42.pt",
        610630
    ),
    "Transformer": (
        PaperTransformer,
        BASE / "transformer_paper_architecture_results/seed42/transformer_5402_seed42.pt",
        274310
    )
}

def load_model(name):

    model_class, checkpoint, expected_params = MODEL_CONFIGS[name]

    assert checkpoint.exists(), f"Missing: {checkpoint}"

    state = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=True
    )

    if name == "Transformer":
        max_len = state["positional_encoding.pe"].shape[1]
        model = model_class(max_len=max_len)
    else:
        model = model_class()

    # Strict: all checkpoint tensors must match.
    model.load_state_dict(state, strict=True)

    params = sum(p.numel() for p in model.parameters())

    assert params == expected_params, (
        f"{name}: expected {expected_params}, got {params}"
    )

    model.eval()
    return model

# ============================================================
# 7. RESOLVE ORIGINAL AUDIO PATHS
# ============================================================

test_df = pd.read_csv(
    BASE / "training_indices/test_indices.csv"
)

OLD = "./workspace/"
NEW = "./workspace/"

def resolve_audio_path(path):
    p = str(path)
    return NEW + p[len(OLD):] if p.startswith(OLD) else p

paths = [
    resolve_audio_path(p)
    for p in test_df["path"].tolist()
]

assert len(paths) == 1690
assert all(Path(p).is_file() for p in paths)

# ============================================================
# 8. AUDIO PREPROCESSING
# 16 kHz mono, 4 sec, 64 Mel, n_fft 1024, hop 256
# fmin=0, ref=max, utterance-wise z-score
# ============================================================

TARGET_SR = 16000
MAX_SAMPLES = 64000

def preprocess_audio(path):

    audio, sr = librosa.load(
        path,
        sr=TARGET_SR,
        mono=True
    )

    if len(audio) > MAX_SAMPLES:
        audio = audio[:MAX_SAMPLES]
    elif len(audio) < MAX_SAMPLES:
        audio = np.pad(
            audio,
            (0, MAX_SAMPLES - len(audio))
        )

    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=TARGET_SR,
        n_fft=1024,
        hop_length=256,
        n_mels=64,
        fmin=0,
        power=2.0
    )

    mel_db = librosa.power_to_db(
        mel,
        ref=np.max
    )

    mel_norm = (
        mel_db - mel_db.mean()
    ) / (mel_db.std() + 1e-6)

    assert mel_norm.shape == (64, 251)

    return torch.from_numpy(
        mel_norm.astype(np.float32)
    ).unsqueeze(0)

# ============================================================
# 9. CHECK PREPROCESSING AGAINST SAVED CACHE
# ============================================================

mel_cache = np.load(
    BASE / "preprocessed/ser_logmel_64x251.npy",
    mmap_mode="r"
)

first_index = int(test_df.iloc[0]["cache_index"])

fresh = preprocess_audio(paths[0]).numpy()[0]
cached = np.asarray(mel_cache[first_index])

max_abs_diff = float(
    np.max(np.abs(fresh - cached))
)

mean_abs_diff = float(
    np.mean(np.abs(fresh - cached))
)

print("\nPREPROCESSING CONSISTENCY CHECK")
print("Max absolute difference:", max_abs_diff)
print("Mean absolute difference:", mean_abs_diff)

if not np.allclose(fresh, cached, atol=1e-3, rtol=1e-3):
    print(
        "WARNING: Fresh preprocessing differs from cached "
        "features. Benchmark will use the stated pipeline, "
        "but this mismatch needs investigation before "
        "claiming exact preprocessing equivalence."
    )
else:
    print("PREPROCESSING MATCH VERIFIED")

# ============================================================
# 10. BENCHMARK HELPERS
# ============================================================

# Use 100 distinct test samples, in a fixed order.
rng = np.random.default_rng(42)
sample_indices = rng.choice(
    len(paths),
    size=RUNS,
    replace=False
)

sample_paths = [paths[int(i)] for i in sample_indices]

# Preprocess before starting model-only timing.
model_inputs = [
    preprocess_audio(p)
    for p in sample_paths
]

def percentile_stats(times_ms):
    return {
        "Median_ms": float(np.median(times_ms)),
        "P95_ms": float(np.percentile(times_ms, 95)),
        "Mean_ms": float(np.mean(times_ms)),
        "SD_ms": float(np.std(times_ms, ddof=1))
    }

@torch.inference_mode()
def time_model_only(model):

    # Warm-up not included in recorded measurements.
    for i in range(WARMUPS):
        _ = model(model_inputs[i % RUNS])

    durations = []

    for x in model_inputs:

        t0 = time.perf_counter()

        logits = model(x)
        predicted_class = int(logits.argmax(dim=1).item())

        elapsed = (time.perf_counter() - t0) * 1000

        durations.append(elapsed)

    return durations

@torch.inference_mode()
def time_end_to_end(model):

    for i in range(WARMUPS):
        x = preprocess_audio(sample_paths[i % RUNS])
        logits = model(x)
        _ = int(logits.argmax(dim=1).item())

    durations = []

    for path in sample_paths:

        t0 = time.perf_counter()

        # Audio loading + processing
        x = preprocess_audio(path)

        # Model inference + prediction
        logits = model(x)
        predicted_class = int(logits.argmax(dim=1).item())

        elapsed = (time.perf_counter() - t0) * 1000

        durations.append(elapsed)

    return durations

# ============================================================
# 11. RUN ALL FOUR MODELS
# ============================================================

rows = []
raw_timings = []

print("\n" + "=" * 65)
print("STARTING CPU LATENCY BENCHMARK")
print("=" * 65)

for model_name in MODEL_CONFIGS:

    print(f"\nMODEL: {model_name}", flush=True)

    model = load_model(model_name)

    print(
        "Parameters:",
        sum(p.numel() for p in model.parameters())
    )

    model_only_times = time_model_only(model)
    end_to_end_times = time_end_to_end(model)

    for timing_type, times in [
        ("Model-only", model_only_times),
        ("End-to-end", end_to_end_times)
    ]:

        stats = percentile_stats(times)

        row = {
            "Model": model_name,
            "Seed": 42,
            "Timing": timing_type,
            "Warmups": WARMUPS,
            "Timed_Runs": RUNS,
            "Batch_Size": BATCH_SIZE,
            "Logical_CPU_Cores": CPU_CORES,
            "Torch_Threads": torch.get_num_threads(),
            **stats
        }

        rows.append(row)

        print(
            f"{timing_type}: "
            f"Median={stats['Median_ms']:.3f} ms | "
            f"P95={stats['P95_ms']:.3f} ms",
            flush=True
        )

        for run_id, t in enumerate(times, 1):
            raw_timings.append({
                "Model": model_name,
                "Timing": timing_type,
                "Run": run_id,
                "Latency_ms": float(t)
            })

    del model
    gc.collect()

# ============================================================
# 12. SAVE RESULTS
# ============================================================

summary = pd.DataFrame(rows)
raw = pd.DataFrame(raw_timings)

summary_path = OUT / "cpu_latency_summary.csv"
raw_path = OUT / "cpu_latency_raw_800_measurements.csv"

summary.to_csv(summary_path, index=False)
raw.to_csv(raw_path, index=False)

try:
    import psutil
    physical_cores = psutil.cpu_count(logical=False)
except ImportError:
    physical_cores = None

environment = {
    "device": "CPU",
    "processor": platform.processor(),
    "platform": platform.platform(),
    "logical_cpu_cores": CPU_CORES,
    "physical_cpu_cores_reported": physical_cores,
    "torch_threads": torch.get_num_threads(),
    "pytorch_version": torch.__version__,
    "numpy_version": np.__version__,
    "librosa_version": librosa.__version__,
    "batch_size": BATCH_SIZE,
    "warmups_per_model_per_timing": WARMUPS,
    "timed_runs_per_model_per_timing": RUNS,
    "seed_checkpoint": 42,
    "preprocessing_max_abs_cache_diff": max_abs_diff,
    "preprocessing_mean_abs_cache_diff": mean_abs_diff,
    "preprocessing_matches_cache": bool(
        np.allclose(fresh, cached, atol=1e-3, rtol=1e-3)
    ),
    "timing_note": (
        "End-to-end includes disk-backed audio file loading, "
        "resampling, fixed-length padding/truncation, "
        "log-Mel extraction, normalization, model forward, "
        "and argmax. Does not include microphone acquisition."
    ),
    "hardware_note": (
        "Measured on the actual Colab CPU allocation, "
        "not a verified four-physical-core system."
    )
}

with open(
    OUT / "cpu_latency_environment.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(environment, f, indent=2)

print("\n" + "=" * 65)
print("R2-6 — FINAL CPU LATENCY RESULTS")
print("=" * 65)

print(
    summary[
        ["Model", "Timing", "Median_ms", "P95_ms"]
    ].round(3).to_string(index=False)
)

print("\nFiles saved:")
print(summary_path)
print(raw_path)
print(OUT / "cpu_latency_environment.json")

print("\nR2-6 CPU LATENCY BENCHMARK COMPLETED")
