# ============================================================
# SAVE OFFICIAL 400 / SEED 42 RESULT
# THEN RUN ALL REMAINING WAV2VEC2 EXPERIMENTS
# ============================================================

import os
import pandas as pd

RESULTS_FILE = "./workspace/wav2vec2_all_runs_results.csv"

# ------------------------------------------------------------
# 1. SAVE THE OFFICIAL CHECK WE JUST FINISHED
# ------------------------------------------------------------

if os.path.exists(RESULTS_FILE):
    all_results = pd.read_csv(RESULTS_FILE)
else:
    all_results = pd.DataFrame()

already_saved = False

if len(all_results) > 0:
    already_saved = (
        (all_results["train_size"] == 400)
        &
        (all_results["seed"] == 42)
    ).any()

if not already_saved:

    all_results = pd.concat(
        [
            all_results,
            pd.DataFrame([official_check])
        ],
        ignore_index=True
    )

    all_results.to_csv(
        RESULTS_FILE,
        index=False
    )

    print("✅ Saved official 400 | seed 42")

else:
    print("⏭️ 400 | seed 42 already saved")


# ------------------------------------------------------------
# 2. VERIFY PROTOCOL
# ------------------------------------------------------------

print("\n==============================")
print("FINAL WAV2VEC2 PROTOCOL")
print("==============================")

print("Max epochs:", MAX_EPOCHS)
print("Patience:", PATIENCE)
print("Batch size:", BATCH_SIZE)
print("Grad accumulation:", GRAD_ACCUM)
print(
    "Effective batch:",
    BATCH_SIZE * GRAD_ACCUM
)
print("Learning rate:", LEARNING_RATE)

assert MAX_EPOCHS == 15
assert PATIENCE == 3


# ------------------------------------------------------------
# 3. RUN REMAINING EXPERIMENTS
# ------------------------------------------------------------

for train_size in TRAIN_SIZES:

    for seed in SEEDS:

        # reload results every iteration
        # so resume remains safe
        if os.path.exists(RESULTS_FILE):
            all_results = pd.read_csv(
                RESULTS_FILE
            )
        else:
            all_results = pd.DataFrame()

        if len(all_results) > 0:

            already_done = (
                (
                    all_results[
                        "train_size"
                    ] == train_size
                )
                &
                (
                    all_results[
                        "seed"
                    ] == seed
                )
            ).any()

        else:
            already_done = False

        if already_done:

            print(
                f"\n⏭️ SKIP | "
                f"size={train_size} | "
                f"seed={seed}"
            )

            continue

        # --------------------------------------------
        # RUN EXPERIMENT
        # --------------------------------------------

        result = run_w2v(
            train_size=train_size,
            seed=seed
        )

        # --------------------------------------------
        # SAVE IMMEDIATELY
        # --------------------------------------------

        if os.path.exists(
            RESULTS_FILE
        ):
            current = pd.read_csv(
                RESULTS_FILE
            )
        else:
            current = pd.DataFrame()

        current = pd.concat(
            [
                current,
                pd.DataFrame(
                    [result]
                )
            ],
            ignore_index=True
        )

        current.to_csv(
            RESULTS_FILE,
            index=False
        )

        print(
            f"\n✅ PERMANENTLY SAVED | "
            f"size={train_size} | "
            f"seed={seed}"
        )

        print(
            f"Completed runs: "
            f"{len(current)}/21"
        )


# ============================================================
# FINISHED
# ============================================================

final_df = pd.read_csv(
    RESULTS_FILE
)

print("\n======================================")
print("✅ WAV2VEC2 EXPERIMENTS FINISHED")
print("======================================")

print(
    "Total runs:",
    len(final_df)
)

print(
    final_df[
        [
            "train_size",
            "seed",
            "best_epoch",
            "best_val_macro_f1",
            "accuracy",
            "macro_f1",
            "balanced_accuracy"
        ]
    ]
    .sort_values(
        [
            "train_size",
            "seed"
        ]
    )
    .round(4)
    .to_string(index=False)
)