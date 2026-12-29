# =========================================================
# 10) TRANSFORMER LATENCY
# =========================================================

transformer_latencies = []

transformer_model.eval()

with torch.no_grad():

    for i in range(min(200, len(test_df))):

        row = test_df.iloc[i]

        mfcc = extract_mfcc(
            row["path"]
        )

        x = torch.tensor(
            mfcc,
            dtype=torch.float32
        ).unsqueeze(0).to(device)

        if device.type == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()

        _ = transformer_model(x)

        if device.type == "cuda":
            torch.cuda.synchronize()

        end = time.perf_counter()

        transformer_latencies.append(
            end - start
        )

transformer_latencies = np.array(
    transformer_latencies
)

transformer_median_latency = np.median(
    transformer_latencies
)

transformer_p95_latency = np.percentile(
    transformer_latencies,
    95
)