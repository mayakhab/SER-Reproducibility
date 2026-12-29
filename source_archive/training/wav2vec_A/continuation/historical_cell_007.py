import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SPLIT_SEED = 42

# ============================================================
# 1. EXACT SPEAKER SPLIT USING default_rng
# ============================================================

def assign_speakers_exact(df, corpus):

    sub = df[
        df["corpus"] == corpus
    ].copy()

    speakers = np.array(
        sorted(sub["speaker"].unique())
    )

    rng = np.random.default_rng(SPLIT_SEED)
    speakers = rng.permutation(speakers)

    if corpus == "CREMA":
        n_train = 58
        n_val = 15

    elif corpus == "RAVDESS":
        n_train = 15
        n_val = 4

    else:
        raise ValueError(
            f"Unknown corpus: {corpus}"
        )

    train_sp = set(
        speakers[:n_train]
    )

    val_sp = set(
        speakers[
            n_train:n_train+n_val
        ]
    )

    test_sp = set(
        speakers[
            n_train+n_val:
        ]
    )

    return (
        train_sp,
        val_sp,
        test_sp
    )


# ============================================================
# 2. SPLIT EACH CORPUS
# ============================================================

(
    crema_train_sp,
    crema_val_sp,
    crema_test_sp
) = assign_speakers_exact(
    master_df,
    "CREMA"
)

(
    rav_train_sp,
    rav_val_sp,
    rav_test_sp
) = assign_speakers_exact(
    master_df,
    "RAVDESS"
)


train_speakers = (
    crema_train_sp |
    rav_train_sp
)

val_speakers = (
    crema_val_sp |
    rav_val_sp
)

test_speakers = (
    crema_test_sp |
    rav_test_sp
)


# ============================================================
# 3. CHECK SPEAKER LEAKAGE
# ============================================================

assert len(
    train_speakers &
    val_speakers
) == 0

assert len(
    train_speakers &
    test_speakers
) == 0

assert len(
    val_speakers &
    test_speakers
) == 0


# ============================================================
# 4. CREATE DATA SPLITS
# ============================================================

train_df = (
    master_df[
        master_df["speaker"]
        .isin(train_speakers)
    ]
    .sort_values("sample_key")
    .reset_index(drop=True)
)

val_df = (
    master_df[
        master_df["speaker"]
        .isin(val_speakers)
    ]
    .sort_values("sample_key")
    .reset_index(drop=True)
)

test_df = (
    master_df[
        master_df["speaker"]
        .isin(test_speakers)
    ]
    .sort_values("sample_key")
    .reset_index(drop=True)
)


# ============================================================
# 5. PRINT COUNTS
# ============================================================

print("=" * 70)
print("FINAL CLEAN SPEAKER-INDEPENDENT SPLIT")
print("=" * 70)

print("Train:", len(train_df))
print("Validation:", len(val_df))
print("Test:", len(test_df))

print("\nSpeakers:")
print(
    "Train:",
    train_df["speaker"].nunique()
)

print(
    "Validation:",
    val_df["speaker"].nunique()
)

print(
    "Test:",
    test_df["speaker"].nunique()
)

print("\nCorpus counts:")

for name, df in [
    ("TRAIN", train_df),
    ("VALIDATION", val_df),
    ("TEST", test_df)
]:

    print(
        f"\n{name}"
    )

    print(
        df["corpus"]
        .value_counts()
    )


print("\nEmotion counts:")

for name, df in [
    ("TRAIN", train_df),
    ("VALIDATION", val_df),
    ("TEST", test_df)
]:

    print(
        f"\n{name}"
    )

    print(
        df["emotion"]
        .value_counts()
        .sort_index()
    )


# ============================================================
# 6. HARD CHECKS
# ============================================================

assert len(train_df) == 5402
assert len(val_df) == 1406
assert len(test_df) == 1690

assert train_df["speaker"].nunique() == 73
assert val_df["speaker"].nunique() == 19
assert test_df["speaker"].nunique() == 23

# corpus counts
assert (
    train_df["corpus"]
    .value_counts()
    .to_dict()
    == {
        "CREMA": 4742,
        "RAVDESS": 660
    }
)

assert (
    val_df["corpus"]
    .value_counts()
    .to_dict()
    == {
        "CREMA": 1230,
        "RAVDESS": 176
    }
)

assert (
    test_df["corpus"]
    .value_counts()
    .to_dict()
    == {
        "CREMA": 1470,
        "RAVDESS": 220
    }
)

print(
    "\n✅ SPEAKER SPLIT EXACTLY MATCHES CLEAN EXPERIMENT"
)


# ============================================================
# 7. SAVE FIXED SPLITS
# ============================================================

master_df.to_csv(
    "./workspace/master_split_clean.csv",
    index=False
)

train_df.to_csv(
    "./workspace/train_full_5402.csv",
    index=False
)

val_df.to_csv(
    "./workspace/validation_fixed.csv",
    index=False
)

test_df.to_csv(
    "./workspace/test_fixed.csv",
    index=False
)


# ============================================================
# 8. CREATE NESTED TRAINING SUBSETS
# ============================================================

full_train = train_df.copy()

full_train["stratum"] = (
    full_train["emotion"].astype(str)
    + "__"
    + full_train["corpus"].astype(str)
)

subsets = {
    5402: full_train.copy()
}

current = full_train.copy()

# build backwards to guarantee:
# 400 ⊂ 800 ⊂ 1200 ⊂ 2000 ⊂ 3000 ⊂ 4000 ⊂ 5402

for target_size in [
    4000,
    3000,
    2000,
    1200,
    800,
    400
]:

    selected, _ = train_test_split(
        current,
        train_size=target_size,
        random_state=42,
        stratify=current["stratum"]
    )

    selected = (
        selected
        .sort_values("sample_key")
        .reset_index(drop=True)
    )

    subsets[target_size] = selected

    current = selected


# ============================================================
# 9. SAVE SUBSETS
# ============================================================

sizes = [
    400,
    800,
    1200,
    2000,
    3000,
    4000,
    5402
]

for size in sizes:

    out = subsets[size].copy()

    if "stratum" in out.columns:
        out = out.drop(
            columns=["stratum"]
        )

    out.to_csv(
        f"./workspace/train_{size}.csv",
        index=False
    )


# ============================================================
# 10. VERIFY NESTING
# ============================================================

for small, large in zip(
    sizes[:-1],
    sizes[1:]
):

    small_keys = set(
        subsets[small][
            "sample_key"
        ]
    )

    large_keys = set(
        subsets[large][
            "sample_key"
        ]
    )

    assert small_keys.issubset(
        large_keys
    )


# ============================================================
# 11. VERIFY IMPORTANT SUBSET DISTRIBUTIONS
# ============================================================

expected = {

    3000: {
        "CREMA": 2633,
        "RAVDESS": 367
    },

    4000: {
        "CREMA": 3511,
        "RAVDESS": 489
    },

    5402: {
        "CREMA": 4742,
        "RAVDESS": 660
    }
}


print("\n" + "=" * 70)
print("WAV2VEC2 SUBSETS TO BE TRAINED")
print("=" * 70)

for size in [
    3000,
    4000,
    5402
]:

    df = subsets[size]

    counts = (
        df["corpus"]
        .value_counts()
        .to_dict()
    )

    print(
        f"\nTRAIN SIZE = {size}"
    )

    print(
        "Corpus:",
        counts
    )

    print(
        "Emotions:"
    )

    print(
        df["emotion"]
        .value_counts()
        .sort_index()
    )

    assert counts == expected[size]


print(
    "\n✅ ALL SPLITS SAVED"
)

print(
    "✅ ZERO SPEAKER OVERLAP"
)

print(
    "✅ NESTED SUBSETS VERIFIED"
)

print(
    "✅ READY FOR WAV2VEC2 CACHE"
)