# =========================================================
# 11) WAV2VEC2 LATENCY
# =========================================================

wav_latencies = []

wav2vec_model.eval()

with torch.no_grad():

    for i in range(min(200, len(test_df))):

        row = test_df.iloc[i]

        audio = load_audio(
            row["path"]
        )

        wav_inputs = feature_extractor(
            audio,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt"
        )

        x = wav_inputs[
            "input_values"
        ].to(device)

        if device.type == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()

        _ = wav2vec_model(
            input_values=x
        )

        if device.type == "cuda":
            torch.cuda.synchronize()

        end = time.perf_counter()

        wav_latencies.append(
            end - start
        )

wav_latencies = np.array(
    wav_latencies
)

wav_median_latency = np.median(
    wav_latencies
)

wav_p95_latency = np.percentile(
    wav_latencies,
    95
)