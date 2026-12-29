# =========================================================
# 12) FUSION LATENCY
# =========================================================

fusion_latencies = []

transformer_model.eval()
wav2vec_model.eval()

with torch.no_grad():

    for i in range(min(200, len(test_df))):

        row = test_df.iloc[i]

        # Transformer input
        mfcc = extract_mfcc(
            row["path"]
        )

        t_input = torch.tensor(
            mfcc,
            dtype=torch.float32
        ).unsqueeze(0).to(device)

        # Wav2Vec input
        audio = load_audio(
            row["path"]
        )

        wav_inputs = feature_extractor(
            audio,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt"
        )

        w_input = wav_inputs[
            "input_values"
        ].to(device)

        if device.type == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()

        t_logits = transformer_model(
            t_input
        )

        w_logits = wav2vec_model(
            input_values=w_input
        ).logits

        t_probs = torch.softmax(
            t_logits,
            dim=1
        )

        w_probs = torch.softmax(
            w_logits,
            dim=1
        )

        fusion_probs = (
            best_transformer_weight * t_probs
            +
            best_wav_weight * w_probs
        )

        _ = torch.argmax(
            fusion_probs,
            dim=1
        )

        if device.type == "cuda":
            torch.cuda.synchronize()

        end = time.perf_counter()

        fusion_latencies.append(
            end - start
        )

fusion_latencies = np.array(
    fusion_latencies
)

fusion_median_latency = np.median(
    fusion_latencies
)

fusion_p95_latency = np.percentile(
    fusion_latencies,
    95
)

print("LATENCY RESULTS")
print("--------------------------------")

print(
    f"Transformer Median: "
    f"{transformer_median_latency:.6f} sec"
)

print(
    f"Transformer P95:    "
    f"{transformer_p95_latency:.6f} sec"
)

print()

print(
    f"Wav2Vec2 Median: "
    f"{wav_median_latency:.6f} sec"
)

print(
    f"Wav2Vec2 P95:    "
    f"{wav_p95_latency:.6f} sec"
)

print()

print(
    f"Fusion Median: "
    f"{fusion_median_latency:.6f} sec"
)

print(
    f"Fusion P95:    "
    f"{fusion_p95_latency:.6f} sec"
)