# ============================================================
# FINAL PERFORMANCE–EFFICIENCY TRADE-OFF ANALYSIS
# Full Training Set = 5402
# NO TRAINING
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# 1. PATHS
# ============================================================

OUT_DIR = "./workspace/SER_FINAL_ANALYSIS"

RESULTS_FILE = os.path.join(
    OUT_DIR,
    "SER_5models_7sizes_master_results.csv"
)

EFFICIENCY_FILE = os.path.join(
    OUT_DIR,
    "SER_efficiency_benchmark.csv"
)

assert os.path.exists(RESULTS_FILE), (
    f"❌ Missing: {RESULTS_FILE}"
)

assert os.path.exists(EFFICIENCY_FILE), (
    f"❌ Missing: {EFFICIENCY_FILE}"
)

print("=" * 100)
print("PERFORMANCE–EFFICIENCY TRADE-OFF")
print("=" * 100)


# ============================================================
# 2. LOAD RESULTS
# ============================================================

results = pd.read_csv(
    RESULTS_FILE
)

eff = pd.read_csv(
    EFFICIENCY_FILE
)


# ============================================================
# 3. KEEP FULL TRAINING SET = 5402
# ============================================================

full = results[
    results["train_size"] == 5402
].copy()

tradeoff = full.merge(
    eff,
    on="model",
    how="inner"
)

assert len(tradeoff) == 5, (
    f"Expected 5 models, found {len(tradeoff)}"
)


# ============================================================
# 4. SELECT IMPORTANT COLUMNS
# ============================================================

tradeoff = tradeoff[
    [
        "model",

        "accuracy_mean",
        "accuracy_sd",

        "macro_f1_mean",
        "macro_f1_sd",

        "balanced_accuracy_mean",
        "balanced_accuracy_sd",

        "parameters",
        "model_size_mb",

        "latency_median_ms",
        "latency_p95_ms",

        "throughput_samples_per_sec"
    ]
].copy()


# ============================================================
# 5. USEFUL DERIVED VALUES
# ============================================================

tradeoff[
    "parameters_millions"
] = (
    tradeoff["parameters"]
    / 1_000_000
)

tradeoff[
    "macro_f1_percentage"
] = (
    tradeoff["macro_f1_mean"]
    * 100
)


# ============================================================
# 6. PARETO FRONT FUNCTION
#
# Better = higher Macro-F1
# Better = lower computational cost
# ============================================================

def pareto_front(
    dataframe,
    cost_col,
    performance_col
):

    df_sorted = dataframe.sort_values(
        cost_col,
        ascending=True
    ).copy()

    best_performance_so_far = -np.inf

    pareto_models = []

    for _, row in df_sorted.iterrows():

        performance = row[
            performance_col
        ]

        if performance > best_performance_so_far:

            pareto_models.append(
                row["model"]
            )

            best_performance_so_far = (
                performance
            )

    return pareto_models


# ============================================================
# 7. LATENCY PARETO FRONT
# ============================================================

latency_pareto = pareto_front(
    tradeoff,
    cost_col="latency_median_ms",
    performance_col="macro_f1_mean"
)

tradeoff[
    "pareto_latency"
] = tradeoff[
    "model"
].isin(
    latency_pareto
)


# ============================================================
# 8. PARAMETER PARETO FRONT
# ============================================================

parameter_pareto = pareto_front(
    tradeoff,
    cost_col="parameters",
    performance_col="macro_f1_mean"
)

tradeoff[
    "pareto_parameters"
] = tradeoff[
    "model"
].isin(
    parameter_pareto
)


# ============================================================
# 9. FINAL TABLE
# ============================================================

tradeoff = tradeoff.sort_values(
    "macro_f1_mean",
    ascending=False
).reset_index(
    drop=True
)

print(
    "\n"
    + "=" * 120
)

print(
    "FINAL PERFORMANCE–EFFICIENCY TABLE"
)

print(
    "=" * 120
)

display_cols = [
    "model",
    "macro_f1_mean",
    "macro_f1_sd",
    "parameters",
    "model_size_mb",
    "latency_median_ms",
    "latency_p95_ms",
    "throughput_samples_per_sec",
    "pareto_latency",
    "pareto_parameters"
]

print(
    tradeoff[
        display_cols
    ]
    .round(
        {
            "macro_f1_mean": 4,
            "macro_f1_sd": 4,
            "model_size_mb": 3,
            "latency_median_ms": 3,
            "latency_p95_ms": 3,
            "throughput_samples_per_sec": 2
        }
    )
    .to_string(
        index=False
    )
)


# ============================================================
# 10. PRINT PARETO MODELS
# ============================================================

print(
    "\nPareto-efficient models "
    "(Macro-F1 vs latency):"
)

print(
    " → ".join(
        latency_pareto
    )
)

print(
    "\nPareto-efficient models "
    "(Macro-F1 vs parameters):"
)

print(
    " → ".join(
        parameter_pareto
    )
)


# ============================================================
# 11. FIGURE 1
# MACRO-F1 VS MEDIAN GPU LATENCY
# ============================================================

plt.figure(
    figsize=(8, 6)
)

plt.scatter(
    tradeoff["latency_median_ms"],
    tradeoff["macro_f1_mean"],
    s=90
)


# labels
for _, row in tradeoff.iterrows():

    plt.annotate(
        row["model"],
        (
            row["latency_median_ms"],
            row["macro_f1_mean"]
        ),
        xytext=(7, 6),
        textcoords="offset points",
        fontsize=10
    )


# Pareto line
pareto_latency_df = (
    tradeoff[
        tradeoff["pareto_latency"]
    ]
    .sort_values(
        "latency_median_ms"
    )
)

plt.plot(
    pareto_latency_df[
        "latency_median_ms"
    ],
    pareto_latency_df[
        "macro_f1_mean"
    ],
    linestyle="--",
    linewidth=1.5,
    label="Pareto frontier"
)

plt.xlabel(
    "Median GPU Inference Latency (ms)"
)

plt.ylabel(
    "Macro-F1"
)

plt.title(
    "Performance–Latency Trade-off at Full Training Size (5402)"
)

plt.grid(
    alpha=0.25
)

plt.legend()

plt.tight_layout()

LATENCY_FIG = os.path.join(
    OUT_DIR,
    "Figure_Performance_vs_Latency.png"
)

plt.savefig(
    LATENCY_FIG,
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 12. FIGURE 2
# MACRO-F1 VS PARAMETERS
#
# Log scale because Wav2Vec2 has ~94.6M parameters
# while other models are <1M.
# ============================================================

plt.figure(
    figsize=(8, 6)
)

plt.scatter(
    tradeoff["parameters"],
    tradeoff["macro_f1_mean"],
    s=90
)


for _, row in tradeoff.iterrows():

    plt.annotate(
        row["model"],
        (
            row["parameters"],
            row["macro_f1_mean"]
        ),
        xytext=(7, 6),
        textcoords="offset points",
        fontsize=10
    )


pareto_param_df = (
    tradeoff[
        tradeoff[
            "pareto_parameters"
        ]
    ]
    .sort_values(
        "parameters"
    )
)

plt.plot(
    pareto_param_df[
        "parameters"
    ],
    pareto_param_df[
        "macro_f1_mean"
    ],
    linestyle="--",
    linewidth=1.5,
    label="Pareto frontier"
)

plt.xscale(
    "log"
)

plt.xlabel(
    "Number of Parameters (log scale)"
)

plt.ylabel(
    "Macro-F1"
)

plt.title(
    "Performance–Model Complexity Trade-off at Full Training Size (5402)"
)

plt.grid(
    alpha=0.25
)

plt.legend()

plt.tight_layout()

PARAM_FIG = os.path.join(
    OUT_DIR,
    "Figure_Performance_vs_Parameters.png"
)

plt.savefig(
    PARAM_FIG,
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 13. FIGURE 3
# MODEL SIZE VS MACRO-F1
# ============================================================

plt.figure(
    figsize=(8, 6)
)

plt.scatter(
    tradeoff["model_size_mb"],
    tradeoff["macro_f1_mean"],
    s=90
)


for _, row in tradeoff.iterrows():

    plt.annotate(
        row["model"],
        (
            row["model_size_mb"],
            row["macro_f1_mean"]
        ),
        xytext=(7, 6),
        textcoords="offset points",
        fontsize=10
    )


plt.xscale(
    "log"
)

plt.xlabel(
    "Model Size (MB, log scale)"
)

plt.ylabel(
    "Macro-F1"
)

plt.title(
    "Performance–Storage Trade-off at Full Training Size (5402)"
)

plt.grid(
    alpha=0.25
)

plt.tight_layout()

SIZE_FIG = os.path.join(
    OUT_DIR,
    "Figure_Performance_vs_ModelSize.png"
)

plt.savefig(
    SIZE_FIG,
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 14. SAVE FINAL TABLE
# ============================================================

OUTPUT_FILE = os.path.join(
    OUT_DIR,
    "SER_performance_efficiency_tradeoff.csv"
)

tradeoff.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# 15. AUTOMATIC INTERPRETATION NUMBERS
# ============================================================

wav = tradeoff[
    tradeoff["model"] == "Wav2Vec2"
].iloc[0]

cnn_lstm = tradeoff[
    tradeoff["model"] == "CNN-LSTM"
].iloc[0]


f1_difference = (
    wav["macro_f1_mean"]
    -
    cnn_lstm["macro_f1_mean"]
)

latency_ratio = (
    wav["latency_median_ms"]
    /
    cnn_lstm["latency_median_ms"]
)

parameter_ratio = (
    wav["parameters"]
    /
    cnn_lstm["parameters"]
)

size_ratio = (
    wav["model_size_mb"]
    /
    cnn_lstm["model_size_mb"]
)


print(
    "\n"
    + "=" * 100
)

print(
    "KEY WAV2VEC2 vs CNN-LSTM TRADE-OFF"
)

print(
    "=" * 100
)

print(
    f"Macro-F1 advantage of Wav2Vec2: "
    f"{f1_difference:.4f} "
    f"({f1_difference * 100:.2f} percentage points)"
)

print(
    f"Wav2Vec2 median latency is "
    f"{latency_ratio:.1f}× that of CNN-LSTM"
)

print(
    f"Wav2Vec2 has "
    f"{parameter_ratio:.1f}× more parameters"
)

print(
    f"Wav2Vec2 model file is "
    f"{size_ratio:.1f}× larger"
)


print(
    "\n"
    + "=" * 100
)

print(
    "✅ PERFORMANCE–EFFICIENCY ANALYSIS COMPLETE"
)

print(
    "=" * 100
)

print(
    "\nSaved:"
)

print(
    OUTPUT_FILE
)

print(
    LATENCY_FIG
)

print(
    PARAM_FIG
)

print(
    SIZE_FIG
)