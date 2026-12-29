# ============================================================
# RUN ONLY THE 9 REMAINING WAV2VEC2 EXPERIMENTS
# 3000 / 4000 / 5402 × seeds 42 / 123 / 2026
# SAVE AFTER EVERY RUN
# ============================================================

import os
import shutil
import pandas as pd
# Historical Colab import omitted.
# ============================================================
# 1. MOUNT GOOGLE DRIVE
# ============================================================

# Historical Drive mount omitted.

DRIVE_DIR = (
    "./workspace/"
    "SER_Wav2Vec2_Continuation"
)

os.makedirs(
    DRIVE_DIR,
    exist_ok=True
)

print(
    "✅ Drive backup folder:",
    DRIVE_DIR
)


# ============================================================
# 2. LOCAL RESULTS FILE
# ============================================================

RESULTS_FILE_NEW = (
    "./workspace/"
    "wav2vec2_remaining_9_runs.csv"
)

DRIVE_RESULTS_FILE = os.path.join(
    DRIVE_DIR,
    "wav2vec2_remaining_9_runs.csv"
)


# ============================================================
# 3. RESTORE EXISTING RESULTS IF SESSION WAS INTERRUPTED
# ============================================================

if os.path.exists(
    DRIVE_RESULTS_FILE
):

    results_df = pd.read_csv(
        DRIVE_RESULTS_FILE
    )

    results_df.to_csv(
        RESULTS_FILE_NEW,
        index=False
    )

    print(
        f"✅ Restored "
        f"{len(results_df)} "
        f"completed run(s) from Drive"
    )

elif os.path.exists(
    RESULTS_FILE_NEW
):

    results_df = pd.read_csv(
        RESULTS_FILE_NEW
    )

    print(
        f"✅ Found "
        f"{len(results_df)} "
        f"completed local run(s)"
    )

else:

    results_df = pd.DataFrame(
        columns=[
            "model",
            "train_size",
            "seed",
            "best_epoch",
            "best_val_macro_f1",
            "accuracy",
            "macro_f1",
            "balanced_accuracy",
            "macro_precision",
            "macro_recall",
            "training_time_sec"
        ]
    )

    results_df.to_csv(
        RESULTS_FILE_NEW,
        index=False
    )

    print(
        "✅ Fresh results file created"
    )


# ============================================================
# 4. EXPERIMENTS TO RUN
# ============================================================

TRAIN_SIZES = [
    3000,
    4000,
    5402
]

SEEDS = [
    42,
    123,
    2026
]


# ============================================================
# 5. HELPER: BACKUP OUTPUT FILES FOR ONE RUN
# ============================================================

def backup_run_files(
    train_size,
    seed
):

    prefix = (
        f"size{train_size}_seed{seed}"
    )

    source_dir = (
        "./workspace/"
        "wav2vec2_final_results"
    )

    if not os.path.exists(
        source_dir
    ):
        return

    for filename in os.listdir(
        source_dir
    ):

        if filename.startswith(
            prefix
        ):

            src = os.path.join(
                source_dir,
                filename
            )

            dst = os.path.join(
                DRIVE_DIR,
                filename
            )

            shutil.copy2(
                src,
                dst
            )


# ============================================================
# 6. TRAIN
# ============================================================

total_required = (
    len(TRAIN_SIZES)
    * len(SEEDS)
)

for train_size in TRAIN_SIZES:

    for seed in SEEDS:

        # Reload result file before each run
        if os.path.exists(
            RESULTS_FILE_NEW
        ):

            results_df = pd.read_csv(
                RESULTS_FILE_NEW
            )

        # -----------------------------------------------
        # CHECK WHETHER RUN ALREADY COMPLETED
        # -----------------------------------------------

        if len(results_df) > 0:

            already_done = (
                (
                    results_df[
                        "train_size"
                    ] == train_size
                )
                &
                (
                    results_df[
                        "seed"
                    ] == seed
                )
            ).any()

        else:

            already_done = False


        if already_done:

            print(
                "\n⏭️ SKIP ALREADY COMPLETED | "
                f"SIZE={train_size} | "
                f"SEED={seed}"
            )

            continue


        # -----------------------------------------------
        # RUN EXPERIMENT
        # -----------------------------------------------

        print(
            "\n"
            + "#" * 75
        )

        print(
            "STARTING OFFICIAL RUN"
        )

        print(
            f"TRAIN SIZE = {train_size}"
        )

        print(
            f"SEED = {seed}"
        )

        print(
            "#" * 75
        )


        result = run_wav2vec2(
            train_size=train_size,
            seed=seed
        )


        # -----------------------------------------------
        # APPEND RESULT
        # -----------------------------------------------

        results_df = pd.read_csv(
            RESULTS_FILE_NEW
        )

        results_df = pd.concat(
            [
                results_df,
                pd.DataFrame(
                    [result]
                )
            ],
            ignore_index=True
        )


        # Avoid duplicates
        results_df = (
            results_df
            .drop_duplicates(
                subset=[
                    "train_size",
                    "seed"
                ],
                keep="last"
            )
            .sort_values(
                [
                    "train_size",
                    "seed"
                ]
            )
            .reset_index(
                drop=True
            )
        )


        # -----------------------------------------------
        # SAVE LOCALLY
        # -----------------------------------------------

        results_df.to_csv(
            RESULTS_FILE_NEW,
            index=False
        )


        # -----------------------------------------------
        # SAVE TO DRIVE IMMEDIATELY
        # -----------------------------------------------

        results_df.to_csv(
            DRIVE_RESULTS_FILE,
            index=False
        )


        backup_run_files(
            train_size,
            seed
        )


        print(
            "\n✅ PERMANENTLY SAVED"
        )

        print(
            f"SIZE={train_size} | "
            f"SEED={seed}"
        )

        print(
            f"Completed new runs: "
            f"{len(results_df)}"
            f"/{total_required}"
        )

        print(
            "Drive backup:",
            DRIVE_DIR
        )


# ============================================================
# 7. FINAL TABLE
# ============================================================

results_df = pd.read_csv(
    RESULTS_FILE_NEW
)

print(
    "\n"
    + "=" * 75
)

print(
    "FINAL REMAINING WAV2VEC2 RUNS"
)

print(
    "=" * 75
)

display_cols = [
    "train_size",
    "seed",
    "accuracy",
    "macro_f1",
    "balanced_accuracy",
    "macro_precision",
    "macro_recall",
    "best_epoch",
    "best_val_macro_f1",
    "training_time_sec"
]

print(
    results_df[
        display_cols
    ]
    .round(4)
    .to_string(
        index=False
    )
)


# ============================================================
# 8. MEAN ± SD FOR NEW SIZES
# ============================================================

if len(results_df) > 0:

    summary = (
        results_df
        .groupby(
            "train_size"
        )
        .agg(

            runs=(
                "seed",
                "count"
            ),

            accuracy_mean=(
                "accuracy",
                "mean"
            ),

            accuracy_sd=(
                "accuracy",
                "std"
            ),

            macro_f1_mean=(
                "macro_f1",
                "mean"
            ),

            macro_f1_sd=(
                "macro_f1",
                "std"
            ),

            balanced_accuracy_mean=(
                "balanced_accuracy",
                "mean"
            ),

            balanced_accuracy_sd=(
                "balanced_accuracy",
                "std"
            )
        )
        .reset_index()
    )


    summary_file = (
        "./workspace/"
        "wav2vec2_remaining_mean_sd.csv"
    )

    drive_summary_file = (
        os.path.join(
            DRIVE_DIR,
            "wav2vec2_remaining_mean_sd.csv"
        )
    )


    summary.to_csv(
        summary_file,
        index=False
    )

    summary.to_csv(
        drive_summary_file,
        index=False
    )


    print(
        "\n"
        + "=" * 75
    )

    print(
        "MEAN ± SD"
    )

    print(
        "=" * 75
    )

    print(
        summary
        .round(4)
        .to_string(
            index=False
        )
    )


print(
    "\n🎉 FINISHED"
)

print(
    "Results permanently backed up in:"
)

print(
    DRIVE_DIR
)