# ============================================================
# 95% CONFIDENCE INTERVALS
# FOR FINAL 5-MODEL SER RESULTS
# n = 3 seeds
# NO TRAINING
# ============================================================

import os
import numpy as np
import pandas as pd
from scipy.stats import t

OUT_DIR = "./workspace/SER_FINAL_ANALYSIS"

MASTER_FILE = os.path.join(
    OUT_DIR,
    "SER_5models_7sizes_master_results.csv"
)

df = pd.read_csv(MASTER_FILE)

# ============================================================
# CONFIG
# ============================================================

N_SEEDS = 3
DF = N_SEEDS - 1

# Two-sided 95% CI
T_CRIT = t.ppf(
    0.975,
    df=DF
)

print("=" * 100)
print("95% CONFIDENCE INTERVAL ANALYSIS")
print("=" * 100)

print(
    f"Seeds = {N_SEEDS}"
)

print(
    f"Degrees of freedom = {DF}"
)

print(
    f"t critical = {T_CRIT:.4f}"
)


# ============================================================
# FUNCTION
# ============================================================

def add_ci(
    dataframe,
    mean_col,
    sd_col,
    prefix
):

    se = (
        dataframe[sd_col]
        /
        np.sqrt(N_SEEDS)
    )

    margin = (
        T_CRIT
        *
        se
    )

    dataframe[
        f"{prefix}_ci95_low"
    ] = (
        dataframe[mean_col]
        -
        margin
    )

    dataframe[
        f"{prefix}_ci95_high"
    ] = (
        dataframe[mean_col]
        +
        margin
    )

    dataframe[
        f"{prefix}_ci95_margin"
    ] = margin


# ============================================================
# CALCULATE CIs
# ============================================================

add_ci(
    df,
    "accuracy_mean",
    "accuracy_sd",
    "accuracy"
)

add_ci(
    df,
    "macro_f1_mean",
    "macro_f1_sd",
    "macro_f1"
)

add_ci(
    df,
    "balanced_accuracy_mean",
    "balanced_accuracy_sd",
    "balanced_accuracy"
)


# Clip metric bounds to [0,1]
for metric in [
    "accuracy",
    "macro_f1",
    "balanced_accuracy"
]:

    df[
        f"{metric}_ci95_low"
    ] = (
        df[
            f"{metric}_ci95_low"
        ]
        .clip(0, 1)
    )

    df[
        f"{metric}_ci95_high"
    ] = (
        df[
            f"{metric}_ci95_high"
        ]
        .clip(0, 1)
    )


# ============================================================
# PRETTY MACRO-F1 TABLE
# ============================================================

def pretty_ci(row):

    return (
        f"{row['macro_f1_mean']:.4f} "
        f"[{row['macro_f1_ci95_low']:.4f}, "
        f"{row['macro_f1_ci95_high']:.4f}]"
    )


df[
    "Macro-F1 Mean [95% CI]"
] = df.apply(
    pretty_ci,
    axis=1
)


print(
    "\n"
    + "=" * 110
)

print(
    "MACRO-F1 WITH 95% CI"
)

print(
    "=" * 110
)

print(
    df[
        [
            "model",
            "train_size",
            "Macro-F1 Mean [95% CI]"
        ]
    ]
    .to_string(
        index=False
    )
)


# ============================================================
# FULL DATA = 5402 ONLY
# ============================================================

full = (
    df[
        df["train_size"] == 5402
    ]
    .sort_values(
        "macro_f1_mean",
        ascending=False
    )
    .copy()
)


print(
    "\n"
    + "=" * 110
)

print(
    "FULL-DATA MODEL COMPARISON — 5402"
)

print(
    "=" * 110
)

print(
    full[
        [
            "model",
            "macro_f1_mean",
            "macro_f1_sd",
            "macro_f1_ci95_low",
            "macro_f1_ci95_high"
        ]
    ]
    .round(4)
    .to_string(
        index=False
    )
)


# ============================================================
# SAVE
# ============================================================

OUTPUT_FILE = os.path.join(
    OUT_DIR,
    "SER_5models_results_with_95CI.csv"
)

df.to_csv(
    OUTPUT_FILE,
    index=False
)


FULL_FILE = os.path.join(
    OUT_DIR,
    "SER_full_data_5402_with_95CI.csv"
)

full.to_csv(
    FULL_FILE,
    index=False
)


print(
    "\n✅ Saved:"
)

print(
    OUTPUT_FILE
)

print(
    FULL_FILE
)

print(
    "\nIMPORTANT:"
)

print(
    "95% CIs describe uncertainty across the 3 seeds."
)

print(
    "Do NOT interpret overlapping/non-overlapping CIs "
    "as a formal significance test."
)