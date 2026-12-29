# ============================================================
# FINAL LSTM PROTOCOL
# 35 max epochs / patience 7
# ============================================================

EPOCHS = 35
PATIENCE = 7

LSTM_RESULTS_DIR = "./workspace/lstm_final_results_35ep"

import os
os.makedirs(
    LSTM_RESULTS_DIR,
    exist_ok=True
)

FINAL_LSTM_FILE = (
    "./workspace/lstm_final_35ep_all_runs.csv"
)

TRAIN_SIZES = [
    400,
    800,
    1200,
    2000,
    3000,
    4000,
    5402
]

SEEDS = [
    42,
    123,
    2026
]

final_lstm_results = []

for train_size in TRAIN_SIZES:

    for seed in SEEDS:

        result = run_lstm_experiment(
            train_size=train_size,
            seed=seed
        )

        final_lstm_results.append(
            result
        )

        pd.DataFrame(
            final_lstm_results
        ).to_csv(
            FINAL_LSTM_FILE,
            index=False
        )

        print(
            f"\n✅ SAVED FINAL LSTM | "
            f"{train_size} | seed {seed}"
        )

print("\n✅ FINAL 35-EPOCH LSTM RUNS COMPLETE")