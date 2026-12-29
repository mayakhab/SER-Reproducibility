REMAINING_SIZES = [
    800,
    1200,
    2000,
    3000,
    4000,
    5402
]

SEEDS = [42, 123, 2026]

results_file = "./workspace/cnn_all_runs_results.csv"

all_results = pd.read_csv(results_file)

for train_size in REMAINING_SIZES:

    for seed in SEEDS:

        already_done = (
            (all_results["train_size"] == train_size)
            &
            (all_results["seed"] == seed)
        ).any()

        if already_done:

            print(
                f"⏭️ Already done: "
                f"{train_size} | {seed}"
            )

            continue

        result = run_cnn_experiment(
            train_size,
            seed
        )

        all_results = pd.concat(
            [
                all_results,
                pd.DataFrame([result])
            ],
            ignore_index=True
        )

        all_results.to_csv(
            results_file,
            index=False
        )

        print(
            f"✅ SAVED: "
            f"{train_size} | seed {seed}"
        )


print("\n✅ CNN EXPERIMENTS COMPLETE")