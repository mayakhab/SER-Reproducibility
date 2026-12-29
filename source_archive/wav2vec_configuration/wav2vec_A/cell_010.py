# ============================================================
# REPLACE run_w2v() WITH THIS CORRECTED VERSION
# ============================================================

def run_w2v(train_size, seed):

    print("\n" + "=" * 65)
    print(f"WAV2VEC2 | SIZE={train_size} | SEED={seed}")
    print("=" * 65)

    set_seed(seed)

    # ========================================================
    # DATA
    # ========================================================

    train_df = pd.read_csv(
        f"./workspace/train_{train_size}.csv"
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        Wav2VecDataset(train_df),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        collate_fn=collate_w2v,
        num_workers=0,
        pin_memory=True
    )

    val_loader = DataLoader(
        Wav2VecDataset(val_df_fixed),
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_w2v,
        num_workers=0,
        pin_memory=True
    )

    test_loader = DataLoader(
        Wav2VecDataset(test_df_fixed),
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_w2v,
        num_workers=0,
        pin_memory=True
    )

    # ========================================================
    # MODEL
    # ========================================================

    model = (
        AutoModelForAudioClassification
        .from_pretrained(
            MODEL_NAME,
            num_labels=len(LABELS),
            label2id=label2id,
            id2label=id2label,
            ignore_mismatched_sizes=True
        )
        .to(DEVICE)
    )

    # ========================================================
    # OPTIMIZER
    # ========================================================

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    steps_per_epoch = math.ceil(
        len(train_loader) / GRAD_ACCUM
    )

    total_steps = (
        steps_per_epoch * MAX_EPOCHS
    )

    warmup_steps = int(
        total_steps * 0.10
    )

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )

    # ========================================================
    # SCALER IS DEFINED HERE
    # ========================================================

    scaler = torch.amp.GradScaler("cuda")

    checkpoint = (
        f"./workspace/BEST_W2V_"
        f"{train_size}_{seed}.pt"
    )

    best_val_f1 = -1.0
    best_epoch = -1
    patience_counter = 0

    history = []

    start_time = time.time()

    # ========================================================
    # TRAIN
    # ========================================================

    for epoch in range(
        1,
        MAX_EPOCHS + 1
    ):

        model.train()

        optimizer.zero_grad(
            set_to_none=True
        )

        total_loss = 0.0

        for step, (
            input_values,
            labels
        ) in enumerate(
            train_loader,
            start=1
        ):

            input_values = input_values.to(
                DEVICE,
                non_blocking=True
            )

            labels = labels.to(
                DEVICE,
                non_blocking=True
            )

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16
            ):

                output = model(
                    input_values=input_values,
                    labels=labels
                )

                raw_loss = output.loss

                loss = (
                    raw_loss /
                    GRAD_ACCUM
                )

            scaler.scale(
                loss
            ).backward()

            total_loss += (
                raw_loss.item()
                * labels.size(0)
            )

            # =================================================
            # OPTIMIZER UPDATE
            # =================================================

            if (
                step % GRAD_ACCUM == 0
                or
                step == len(train_loader)
            ):

                scaler.unscale_(
                    optimizer
                )

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0
                )

                # ---------------------------------------------
                # CORRECT AMP-SAFE STEP
                # ---------------------------------------------

                old_scale = scaler.get_scale()

                scaler.step(
                    optimizer
                )

                scaler.update()

                new_scale = scaler.get_scale()

                optimizer_was_skipped = (
                    new_scale < old_scale
                )

                optimizer.zero_grad(
                    set_to_none=True
                )

                if not optimizer_was_skipped:
                    scheduler.step()

                # ---------------------------------------------

        train_loss = (
            total_loss /
            len(train_df)
        )

        # ====================================================
        # VALIDATION
        # ====================================================

        (
            val_metrics,
            _,
            _,
            _
        ) = evaluate_w2v(
            model,
            val_loader
        )

        val_f1 = (
            val_metrics["macro_f1"]
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_macro_f1": val_f1
        })

        print(
            f"Epoch {epoch:02d} | "
            f"Loss={train_loss:.4f} | "
            f"Val Macro-F1={val_f1:.4f}"
        )

        # ====================================================
        # BEST MODEL BASED ON VALIDATION ONLY
        # ====================================================

        if val_f1 > best_val_f1:

            best_val_f1 = val_f1
            best_epoch = epoch

            torch.save(
                model.state_dict(),
                checkpoint
            )

            patience_counter = 0

        else:

            patience_counter += 1

        if patience_counter >= PATIENCE:

            print("Early stopping.")
            break

    training_time = (
        time.time() - start_time
    )

    # ========================================================
    # LOAD BEST MODEL
    # ========================================================

    model.load_state_dict(
        torch.load(
            checkpoint,
            map_location=DEVICE,
            weights_only=True
        )
    )

    # ========================================================
    # VALIDATION OUTPUTS
    # ========================================================

    (
        _,
        val_true,
        val_pred,
        val_prob
    ) = evaluate_w2v(
        model,
        val_loader
    )

    # ========================================================
    # TEST
    # ========================================================

    (
        test_metrics,
        test_true,
        test_pred,
        test_prob
    ) = evaluate_w2v(
        model,
        test_loader
    )

    result = {
        "model": "Wav2Vec2",
        "train_size": train_size,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "accuracy": test_metrics["accuracy"],
        "macro_f1": test_metrics["macro_f1"],
        "balanced_accuracy":
            test_metrics["balanced_accuracy"],
        "macro_precision":
            test_metrics["macro_precision"],
        "macro_recall":
            test_metrics["macro_recall"],
        "training_time_sec":
            training_time
    }

    # ========================================================
    # SAVE PROBABILITIES
    # ========================================================

    prefix = os.path.join(
        RESULTS_DIR,
        f"{train_size}_seed{seed}"
    )

    np.save(
        prefix + "_val_true.npy",
        val_true
    )

    np.save(
        prefix + "_val_prob.npy",
        val_prob
    )

    np.save(
        prefix + "_test_true.npy",
        test_true
    )

    np.save(
        prefix + "_test_pred.npy",
        test_pred
    )

    np.save(
        prefix + "_test_prob.npy",
        test_prob
    )

    pd.DataFrame(
        history
    ).to_csv(
        prefix + "_history.csv",
        index=False
    )

    # Save full-data model
    if train_size == 5402:

        torch.save(
            model.state_dict(),
            prefix + "_model.pt"
        )

    if os.path.exists(checkpoint):
        os.remove(checkpoint)

    # ========================================================
    # RESULTS
    # ========================================================

    print("\nTEST RESULTS")

    print(
        "Accuracy:",
        round(
            result["accuracy"],
            4
        )
    )

    print(
        "Macro-F1:",
        round(
            result["macro_f1"],
            4
        )
    )

    print(
        "Balanced Accuracy:",
        round(
            result["balanced_accuracy"],
            4
        )
    )

    print(
        "Best Epoch:",
        best_epoch
    )

    print(
        "Training Time:",
        round(
            training_time,
            1
        ),
        "sec"
    )

    # ========================================================
    # MEMORY CLEANUP
    # ========================================================

    del model
    del optimizer
    del scheduler
    del scaler

    gc.collect()
    torch.cuda.empty_cache()

    return result


print("✅ Corrected run_w2v() loaded")