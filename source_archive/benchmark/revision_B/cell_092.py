
# ======================================================
# R2-6 — WAV2VEC2 CPU LATENCY BENCHMARK
# Seed 42 | Batch size 1 | 4 CPU threads
# 20 warm-ups | 100 timed runs
# ======================================================

import os
import time
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import Wav2Vec2ForSequenceClassification
pass  # Historical Colab mount omitted.

# 1. Project path
MOUNT = "./workspace"

if not os.path.ismount(MOUNT):
    pass  # Historical Colab mount omitted.

BASE = Path(MOUNT) / "revision"

CHECKPOINT = (
    BASE / "wav2vec2_new_retraining"
    / "seed42" / "best_model"
)

WAVE_PATH = (
    BASE / "preprocessed"
    / "ser_waveforms_64000.npy"
)

TEST_PATH = (
    BASE / "training_indices"
    / "test_indices.csv"
)

assert CHECKPOINT.exists(), "Missing checkpoint"
assert WAVE_PATH.exists(), "Missing waveform cache"
assert TEST_PATH.exists(), "Missing test indices"

# 2. CPU settings
torch.set_num_threads(4)
torch.set_num_interop_threads(1)

DEVICE = torch.device("cpu")
WARMUPS = 20
RUNS = 100

print("Device:", DEVICE)
print("Threads:", torch.get_num_threads())
print("CPU:", platform.processor())

# 3. Load test sample and model
waves = np.load(WAVE_PATH, mmap_mode="r")
test_df = pd.read_csv(TEST_PATH)

assert waves.shape[1] == 64000

sample_index = int(test_df.iloc[0]["cache_index"])

model = (
    Wav2Vec2ForSequenceClassification
    .from_pretrained(
        str(CHECKPOINT),
        local_files_only=True
    )
)

model.to(DEVICE)
model.eval()

assert model.config.num_labels == 6

# 4. Input preprocessing
def prepare_input():
    waveform = np.array(
        waves[sample_index],
        dtype=np.float32,
        copy=True
    )

    waveform = (
        waveform - waveform.mean()
    ) / (waveform.std() + 1e-7)

    return torch.from_numpy(
        waveform.copy()
    ).unsqueeze(0)

input_values = prepare_input()

# 5. Forward pass
@torch.inference_mode()
def forward(x):
    return model(input_values=x).logits

# 6. Model-only benchmark
for _ in range(WARMUPS):
    forward(input_values)

model_times = []

for _ in range(RUNS):
    start = time.perf_counter()
    forward(input_values)
    elapsed = time.perf_counter() - start
    model_times.append(elapsed * 1000)

# 7. End-to-end benchmark
# Includes reading from cached waveform,
# per-utterance normalization,
# tensor creation and model inference.

for _ in range(WARMUPS):
    x = prepare_input()
    forward(x)

e2e_times = []

for _ in range(RUNS):
    start = time.perf_counter()

    x = prepare_input()
    forward(x)

    elapsed = time.perf_counter() - start
    e2e_times.append(elapsed * 1000)

# 8. Summary
def summarize(name, values):
    return {
        "Model": "Wav2Vec2",
        "Seed": 42,
        "Benchmark": name,
        "Device": "CPU",
        "Threads": 4,
        "Batch_Size": 1,
        "Warmups": WARMUPS,
        "Runs": RUNS,
        "Median_ms": float(np.median(values)),
        "P95_ms": float(np.percentile(values, 95)),
        "Mean_ms": float(np.mean(values))
    }

results = pd.DataFrame([
    summarize("Model-only", model_times),
    summarize("End-to-End", e2e_times)
])

# 9. Save results
OUTPUT = BASE / "latency_wav2vec2_cpu"
OUTPUT.mkdir(parents=True, exist_ok=True)

results.to_csv(
    OUTPUT / "wav2vec2_seed42_cpu_latency.csv",
    index=False
)

metadata = {
    "cpu": platform.processor(),
    "platform": platform.platform(),
    "pytorch": torch.__version__,
    "threads": 4,
    "input_source": "cached_64000_sample_waveform",
    "e2e_boundary": (
        "cache read, normalization, tensor creation, "
        "model inference"
    )
}

(OUTPUT / "benchmark_metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\n" + "=" * 60)
print("WAV2VEC2 CPU BENCHMARK COMPLETED")
print("=" * 60)

print(results.to_string(index=False))

print("\nSaved in:", OUTPUT)
