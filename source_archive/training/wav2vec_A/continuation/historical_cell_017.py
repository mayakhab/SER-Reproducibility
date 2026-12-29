# ============================================================
# WAV2VEC2 CALIBRATION ANALYSIS — TRAIN SIZE 5402
# 3 SEEDS
#
# Uncalibrated vs Temperature Scaling
# Temperature selected ONLY on validation set
#
# Metrics:
# - NLL
# - Brier Score
# - ECE
# - Mean Confidence
#
# NO MODEL TRAINING
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.optimize import minimize_scalar
from sklearn.metrics import log_loss, accuracy_score


# ============================================================
# 1. CONFIG
# ============================================================

SEEDS = [42, 123, 2026]
TRAIN_SIZE = 5402

N_CLASSES = 6
N_BINS = 15

OUT_DIR = "./workspace/SER_FINAL_ANALYSIS"
os.makedirs(OUT_DIR, exist_ok=True)


# ============================================================
# 2. LOCATE WAV2VEC2 FILES
# ============================================================

candidate_dirs = [
    "./workspace/wav2vec2_final_results",
    "./workspace/SER_Wav2Vec2_Continuation"
]

RESULT_DIR = None

for d in candidate_dirs:

    required = []

    for seed in SEEDS:

        for split in ["val", "test"]:

            required.extend([
                os.path.join(
                    d,
                    f"size{TRAIN_SIZE}_seed{seed}_{split}_true.npy"
                ),
                os.path.join(
                    d,
                    f"size{TRAIN_SIZE}_seed{seed}_{split}_prob.npy"
                )
            ])

    if all(os.path.exists(x) for x in required):
        RESULT_DIR = d
        break


if RESULT_DIR is None:
    raise FileNotFoundError(
        "❌ Complete validation/test probability files not found."
    )


print("=" * 100)
print("WAV2VEC2 CALIBRATION ANALYSIS")
print("=" * 100)
print("Using:", RESULT_DIR)


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

EPS = 1e-12


def normalize_probs(probs):

    probs = np.asarray(
        probs,
        dtype=np.float64
    )

    probs = np.clip(
        probs,
        EPS,
        1.0
    )

    probs = (
        probs
        /
        probs.sum(
            axis=1,
            keepdims=True
        )
    )

    return probs


def softmax_np(logits):

    logits = (
        logits
        -
        np.max(
            logits,
            axis=1,
            keepdims=True
        )
    )

    exp_logits = np.exp(logits)

    return (
        exp_logits
        /
        exp_logits.sum(
            axis=1,
            keepdims=True
        )
    )


def temperature_scale_probs(
    probs,
    temperature
):

    probs = normalize_probs(probs)

    # log probabilities are equivalent to logits
    # up to an additive constant
    pseudo_logits = np.log(
        probs + EPS
    )

    scaled_logits = (
        pseudo_logits
        / temperature
    )

    return softmax_np(
        scaled_logits
    )


def multiclass_brier(
    y_true,
    probs,
    n_classes
):

    y_onehot = np.eye(
        n_classes
    )[y_true.astype(int)]

    return np.mean(
        np.sum(
            (
                probs
                -
                y_onehot
            ) ** 2,
            axis=1
        )
    )


def compute_ece(
    y_true,
    probs,
    n_bins=15
):

    pred = np.argmax(
        probs,
        axis=1
    )

    confidence = np.max(
        probs,
        axis=1
    )

    correct = (
        pred == y_true
    ).astype(float)

    bin_edges = np.linspace(
        0.0,
        1.0,
        n_bins + 1
    )

    ece = 0.0
    rows = []

    for i in range(n_bins):

        lower = bin_edges[i]
        upper = bin_edges[i + 1]

        if i == n_bins - 1:

            mask = (
                (confidence >= lower)
                &
                (confidence <= upper)
            )

        else:

            mask = (
                (confidence >= lower)
                &
                (confidence < upper)
            )

        n = mask.sum()

        if n == 0:

            rows.append({
                "bin": i,
                "lower": lower,
                "upper": upper,
                "count": 0,
                "accuracy": np.nan,
                "confidence": np.nan
            })

            continue

        bin_acc = correct[mask].mean()

        bin_conf = (
            confidence[mask]
            .mean()
        )

        weight = (
            n
            /
            len(y_true)
        )

        ece += (
            weight
            *
            abs(
                bin_acc
                -
                bin_conf
            )
        )

        rows.append({
            "bin": i,
            "lower": lower,
            "upper": upper,
            "count": n,
            "accuracy": bin_acc,
            "confidence": bin_conf
        })

    return (
        float(ece),
        pd.DataFrame(rows)
    )


def calibration_metrics(
    y_true,
    probs
):

    probs = normalize_probs(
        probs
    )

    pred = np.argmax(
        probs,
        axis=1
    )

    acc = accuracy_score(
        y_true,
        pred
    )

    nll = log_loss(
        y_true,
        probs,
        labels=np.arange(
            N_CLASSES
        )
    )

    brier = multiclass_brier(
        y_true,
        probs,
        N_CLASSES
    )

    ece, bins = compute_ece(
        y_true,
        probs,
        N_BINS
    )

    mean_confidence = np.mean(
        np.max(
            probs,
            axis=1
        )
    )

    return {
        "accuracy": acc,
        "nll": nll,
        "brier": brier,
        "ece": ece,
        "mean_confidence":
            mean_confidence
    }, bins


# ============================================================
# 4. FIND BEST TEMPERATURE ON VALIDATION ONLY
# ============================================================

def find_temperature(
    y_val,
    val_probs
):

    val_probs = normalize_probs(
        val_probs
    )

    pseudo_logits = np.log(
        val_probs + EPS
    )

    def objective(T):

        scaled_probs = (
            softmax_np(
                pseudo_logits / T
            )
        )

        return log_loss(
            y_val,
            scaled_probs,
            labels=np.arange(
                N_CLASSES
            )
        )

    result = minimize_scalar(
        objective,
        bounds=(
            0.05,
            10.0
        ),
        method="bounded"
    )

    return float(
        result.x
    )


# ============================================================
# 5. RUN ALL 3 SEEDS
# ============================================================

rows = []

uncalibrated_bins = []
calibrated_bins = []

for seed in SEEDS:

    print(
        "\n"
        + "=" * 70
    )

    print(
        "Seed:",
        seed
    )

    print(
        "=" * 70
    )

    # --------------------------------------------------------
    # Load validation
    # --------------------------------------------------------

    y_val = np.load(
        os.path.join(
            RESULT_DIR,
            f"size{TRAIN_SIZE}_seed{seed}_val_true.npy"
        )
    )

    val_probs = np.load(
        os.path.join(
            RESULT_DIR,
            f"size{TRAIN_SIZE}_seed{seed}_val_prob.npy"
        )
    )


    # --------------------------------------------------------
    # Load test
    # --------------------------------------------------------

    y_test = np.load(
        os.path.join(
            RESULT_DIR,
            f"size{TRAIN_SIZE}_seed{seed}_test_true.npy"
        )
    )

    test_probs = np.load(
        os.path.join(
            RESULT_DIR,
            f"size{TRAIN_SIZE}_seed{seed}_test_prob.npy"
        )
    )


    # --------------------------------------------------------
    # Validation-selected temperature
    # --------------------------------------------------------

    T = find_temperature(
        y_val,
        val_probs
    )


    # --------------------------------------------------------
    # Original test calibration
    # --------------------------------------------------------

    raw_metrics, raw_bins = (
        calibration_metrics(
            y_test,
            test_probs
        )
    )


    # --------------------------------------------------------
    # Apply validation-selected temperature to TEST
    # --------------------------------------------------------

    calibrated_test_probs = (
        temperature_scale_probs(
            test_probs,
            T
        )
    )

    cal_metrics, cal_bins = (
        calibration_metrics(
            y_test,
            calibrated_test_probs
        )
    )


    raw_bins["seed"] = seed
    cal_bins["seed"] = seed

    uncalibrated_bins.append(
        raw_bins
    )

    calibrated_bins.append(
        cal_bins
    )


    rows.append({

        "seed": seed,

        "temperature":
            T,

        "accuracy_uncalibrated":
            raw_metrics["accuracy"],

        "accuracy_calibrated":
            cal_metrics["accuracy"],

        "nll_uncalibrated":
            raw_metrics["nll"],

        "nll_calibrated":
            cal_metrics["nll"],

        "brier_uncalibrated":
            raw_metrics["brier"],

        "brier_calibrated":
            cal_metrics["brier"],

        "ece_uncalibrated":
            raw_metrics["ece"],

        "ece_calibrated":
            cal_metrics["ece"],

        "confidence_uncalibrated":
            raw_metrics[
                "mean_confidence"
            ],

        "confidence_calibrated":
            cal_metrics[
                "mean_confidence"
            ]
    })


    print(
        f"Validation-selected T: "
        f"{T:.4f}"
    )

    print(
        f"NLL: "
        f"{raw_metrics['nll']:.4f}"
        f" -> "
        f"{cal_metrics['nll']:.4f}"
    )

    print(
        f"Brier: "
        f"{raw_metrics['brier']:.4f}"
        f" -> "
        f"{cal_metrics['brier']:.4f}"
    )

    print(
        f"ECE: "
        f"{raw_metrics['ece']:.4f}"
        f" -> "
        f"{cal_metrics['ece']:.4f}"
    )

    print(
        f"Mean confidence: "
        f"{raw_metrics['mean_confidence']:.4f}"
        f" -> "
        f"{cal_metrics['mean_confidence']:.4f}"
    )

    print(
        f"Accuracy: "
        f"{raw_metrics['accuracy']:.4f}"
        f" -> "
        f"{cal_metrics['accuracy']:.4f}"
    )


# ============================================================
# 6. FINAL SEED TABLE
# ============================================================

results_df = pd.DataFrame(
    rows
)

print(
    "\n"
    + "=" * 120
)

print(
    "CALIBRATION RESULTS — ALL SEEDS"
)

print(
    "=" * 120
)

print(
    results_df
    .round(4)
    .to_string(
        index=False
    )
)


# ============================================================
# 7. MEAN ± SD SUMMARY
# ============================================================

summary_rows = []

metrics = [
    (
        "NLL",
        "nll_uncalibrated",
        "nll_calibrated"
    ),

    (
        "Brier Score",
        "brier_uncalibrated",
        "brier_calibrated"
    ),

    (
        "ECE",
        "ece_uncalibrated",
        "ece_calibrated"
    ),

    (
        "Mean Confidence",
        "confidence_uncalibrated",
        "confidence_calibrated"
    )
]


for name, raw_col, cal_col in metrics:

    summary_rows.append({

        "metric":
            name,

        "uncalibrated_mean":
            results_df[
                raw_col
            ].mean(),

        "uncalibrated_sd":
            results_df[
                raw_col
            ].std(
                ddof=1
            ),

        "calibrated_mean":
            results_df[
                cal_col
            ].mean(),

        "calibrated_sd":
            results_df[
                cal_col
            ].std(
                ddof=1
            ),

        "mean_change":
            (
                results_df[
                    cal_col
                ].mean()
                -
                results_df[
                    raw_col
                ].mean()
            )
    })


summary_df = pd.DataFrame(
    summary_rows
)


print(
    "\n"
    + "=" * 100
)

print(
    "CALIBRATION MEAN ± SD ACROSS 3 SEEDS"
)

print(
    "=" * 100
)

for _, r in summary_df.iterrows():

    print(
        f"{r['metric']:16s} | "
        f"Before: "
        f"{r['uncalibrated_mean']:.4f} ± "
        f"{r['uncalibrated_sd']:.4f} | "
        f"After: "
        f"{r['calibrated_mean']:.4f} ± "
        f"{r['calibrated_sd']:.4f}"
    )


print(
    "\nTemperature:"
)

print(
    f"{results_df['temperature'].mean():.4f} "
    f"± "
    f"{results_df['temperature'].std(ddof=1):.4f}"
)


# ============================================================
# 8. RELIABILITY DIAGRAM
#    Mean bin statistics across seeds
# ============================================================

raw_bins_df = pd.concat(
    uncalibrated_bins,
    ignore_index=True
)

cal_bins_df = pd.concat(
    calibrated_bins,
    ignore_index=True
)


raw_plot = (
    raw_bins_df
    .groupby("bin")
    .agg(
        accuracy=(
            "accuracy",
            "mean"
        ),

        confidence=(
            "confidence",
            "mean"
        ),

        count=(
            "count",
            "sum"
        )
    )
    .reset_index()
)


cal_plot = (
    cal_bins_df
    .groupby("bin")
    .agg(
        accuracy=(
            "accuracy",
            "mean"
        ),

        confidence=(
            "confidence",
            "mean"
        ),

        count=(
            "count",
            "sum"
        )
    )
    .reset_index()
)


# ------------------------------------------------------------
# Uncalibrated figure
# ------------------------------------------------------------

valid = (
    raw_plot["count"] > 0
)

plt.figure(
    figsize=(7, 6)
)

plt.plot(
    [0, 1],
    [0, 1],
    "--",
    label="Perfect calibration"
)

plt.plot(
    raw_plot.loc[
        valid,
        "confidence"
    ],

    raw_plot.loc[
        valid,
        "accuracy"
    ],

    marker="o",
    label="Wav2Vec2"
)

plt.xlabel(
    "Mean Confidence"
)

plt.ylabel(
    "Empirical Accuracy"
)

plt.title(
    "Wav2Vec2 Reliability Diagram\n"
    "Before Calibration"
)

plt.xlim(
    0,
    1
)

plt.ylim(
    0,
    1
)

plt.legend()

plt.grid(
    alpha=0.25
)

plt.tight_layout()

RAW_FIG = os.path.join(
    OUT_DIR,
    "Figure_Wav2Vec2_Reliability_Before_Calibration.png"
)

plt.savefig(
    RAW_FIG,
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ------------------------------------------------------------
# Calibrated figure
# ------------------------------------------------------------

valid = (
    cal_plot["count"] > 0
)

plt.figure(
    figsize=(7, 6)
)

plt.plot(
    [0, 1],
    [0, 1],
    "--",
    label="Perfect calibration"
)

plt.plot(
    cal_plot.loc[
        valid,
        "confidence"
    ],

    cal_plot.loc[
        valid,
        "accuracy"
    ],

    marker="o",
    label="Temperature-scaled Wav2Vec2"
)

plt.xlabel(
    "Mean Confidence"
)

plt.ylabel(
    "Empirical Accuracy"
)

plt.title(
    "Wav2Vec2 Reliability Diagram\n"
    "After Validation-Based Temperature Scaling"
)

plt.xlim(
    0,
    1
)

plt.ylim(
    0,
    1
)

plt.legend()

plt.grid(
    alpha=0.25
)

plt.tight_layout()

CAL_FIG = os.path.join(
    OUT_DIR,
    "Figure_Wav2Vec2_Reliability_After_Calibration.png"
)

plt.savefig(
    CAL_FIG,
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 9. SAVE RESULTS
# ============================================================

results_df.to_csv(
    os.path.join(
        OUT_DIR,
        "Wav2Vec2_5402_calibration_all_seeds.csv"
    ),
    index=False
)

summary_df.to_csv(
    os.path.join(
        OUT_DIR,
        "Wav2Vec2_5402_calibration_mean_sd.csv"
    ),
    index=False
)

raw_plot.to_csv(
    os.path.join(
        OUT_DIR,
        "Wav2Vec2_reliability_bins_uncalibrated.csv"
    ),
    index=False
)

cal_plot.to_csv(
    os.path.join(
        OUT_DIR,
        "Wav2Vec2_reliability_bins_calibrated.csv"
    ),
    index=False
)


print(
    "\n"
    + "=" * 100
)

print(
    "✅ WAV2VEC2 CALIBRATION ANALYSIS COMPLETE"
)

print(
    "=" * 100
)