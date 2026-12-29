MAX_EPOCHS = 15
PATIENCE = 3

BATCH_SIZE = 4
GRAD_ACCUM = 4
LEARNING_RATE = 3e-5

official_check = run_w2v(
    train_size=400,
    seed=42
)

print("\n==============================")
print("OFFICIAL CHECK")
print("==============================")

print(official_check)