# ============================================================
# RUN CNN — 400 samples — 3 seeds
# ============================================================

import pandas as pd
import os

results_400 = []

for seed in [42, 123, 2026]:

    print("\n\n####################################")
    print(f"STARTING SEED {seed}")
    print("####################################")

    result = run_cnn(
        train_size=400,
        seed=seed
    )

    results_400.append(result)

    # save after every seed
    pd.DataFrame(
        results_400
    ).to_csv(
        "./workspace/cnn_400_3seeds.csv",
        index=False
    )

    print(
        f"\n✅ Seed {seed} saved successfully"
    )

print("\n==============================")
print("✅ ALL 3 SEEDS FINISHED")
print("==============================")

print(
    pd.read_csv(
        "./workspace/cnn_400_3seeds.csv"
    )[
        [
            "seed",
            "best_epoch",
            "best_val_macro_f1",
            "accuracy",
            "macro_f1",
            "balanced_accuracy"
        ]
    ].round(4)
)