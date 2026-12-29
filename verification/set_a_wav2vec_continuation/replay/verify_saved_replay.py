"""Validate checkpoint replay CSVs against original predictions and candidate lists.
No dataset audio, checkpoint weights, or network access required.
"""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REFERENCE = HERE.parent
SEEDS = (42, 123, 2026)
LABELS = ["angry", "disgust", "fear", "happy", "neutral", "sad"]


def read_csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def candidates():
    result = {}
    for name, path in (
        ("Earlier", ROOT / "splits/speaker_splits/test.csv"),
        ("Continuation", ROOT / "splits/reconstructed_wav2vec_continuation/speaker_splits/test.csv"),
    ):
        df = read_csv(path)
        assert len(df) == 1690 and not df.filename.duplicated().any()
        df["sample_key"] = df.corpus.replace("CREMA-D", "CREMA") + "__" + df.filename
        result[name] = df.sort_values("sample_key").reset_index(drop=True)
    a, b = result["Earlier"], result["Continuation"]
    assert a.emotion.tolist() == b.emotion.tolist()
    differing = [
        i for i in range(0, 1687, 4)
        if (a.iloc[i:i+4].corpus == "RAVDESS").all()
        and (b.iloc[i:i+4].corpus == "RAVDESS").all()
        and np.sum(a.iloc[i:i+4].filename.to_numpy() != b.iloc[i:i+4].filename.to_numpy()) >= 3
    ]
    selected = [differing[i] for i in np.linspace(0, len(differing)-1, 12, dtype=int)]
    positions = np.array([i+j for i in sorted(set([0, 400, 1000]+selected)) for j in range(4)])
    assert len(positions) == 60
    return result, positions


def probability_hash(p):
    return hashlib.sha256(np.ascontiguousarray(p, dtype="<f4").tobytes()).hexdigest()


def verify():
    meta = json.loads((HERE/"Replay_metadata.json").read_text())
    rows = read_csv(HERE/"Replay_details.csv")
    summary = read_csv(HERE/"Replay_summary.csv")
    compare = read_csv(HERE/"Split_comparison.csv")
    candidates_by_name, positions = candidates()
    a, b = candidates_by_name["Earlier"], candidates_by_name["Continuation"]
    different = a.iloc[positions].filename.to_numpy() != b.iloc[positions].filename.to_numpy()
    assert different.sum() == 48 and (~different).sum() == 12
    assert (a.iloc[positions[~different]].corpus == "CREMA-D").all()
    assert (a.iloc[positions[different]].corpus == "RAVDESS").all()
    assert list(meta["Seeds"]) == list(SEEDS) and meta["Training_Size"] == 5402
    assert not any(meta[k] for k in ["Full_Test_Replayed", "Training_Performed", "Audio_Included", "Weights_Included"])
    assert meta["Batch_Size"] == 4 and meta["Device"] == "cuda"
    assert len(rows) == 360 and len(summary) == 18 and len(compare) == 3
    assert not rows.duplicated(["Seed", "Candidate", "Historical_Position"]).any()
    fingerprints = read_csv(REFERENCE/"Wav2Vec_Set_A_checkpoint_fingerprints.csv")
    actor_coverage = []
    reproduced = []
    per_seed = []
    for seed in SEEDS:
        original = read_csv(REFERENCE/f"size5402_seed{seed}_test_predictions.csv")
        truth = original.True_Label.to_numpy()
        predicted = original.Predicted_Label.to_numpy()
        reference = original[[f"Probability_{i}" for i in range(6)]].to_numpy(np.float32)
        assert np.array_equal(original.Sample_Index.to_numpy(), np.arange(1690))
        assert probability_hash(reference) == meta["Historical_Probability_SHA256"][str(seed)]
        assert fingerprints.loc[fingerprints.Seed==seed,"SHA256"].iloc[0] == meta["Checkpoint_SHA256"][str(seed)]
        errors_by_name = {}
        for name, df in candidates_by_name.items():
            chunk = rows[(rows.Seed==seed)&(rows.Candidate==name)].sort_values("Historical_Position")
            assert np.array_equal(chunk.Historical_Position, positions)
            assert np.array_equal(chunk.Filename, df.iloc[positions].filename)
            assert np.array_equal(chunk.Different_Input, different)
            assert np.array_equal(chunk.True_Label, truth[positions])
            assert np.array_equal(chunk.True_Label, df.iloc[positions].emotion.map(LABELS.index))
            assert np.array_equal(chunk.Historical_Prediction, predicted[positions])
            hp = chunk[[f"Historical_P_{i}" for i in range(6)]].to_numpy(np.float32)
            rp = chunk[[f"Replay_P_{i}" for i in range(6)]].to_numpy(np.float32)
            assert np.array_equal(hp, reference[positions])
            assert np.isfinite(rp).all() and (rp>=0).all() and (rp<=1).all()
            assert np.max(np.abs(rp.sum(axis=1)-1)) <= .001
            assert np.array_equal(rp, rp.astype(np.float16).astype(np.float32))
            assert np.array_equal(chunk.Replay_Prediction, rp.argmax(axis=1))
            error = np.abs(rp-hp)
            assert np.allclose(error.mean(axis=1),chunk.Mean_Abs_Error,atol=1e-8,rtol=1e-6)
            assert np.allclose(error.max(axis=1),chunk.Max_Abs_Error,atol=1e-8,rtol=1e-6)
            errors_by_name[name] = error.mean(axis=1)
            for group, mask in [("CREMA Control",~different),("Different RAVDESS",different),("All",np.ones(len(positions),bool))]:
                result = dict(Seed=int(seed),Candidate=name,Group=group,Samples=int(mask.sum()),
                              Historical_Matches=int((rp.argmax(axis=1)[mask]==predicted[positions][mask]).sum()),
                              Mean_Abs_Error=float(error[mask].mean()),Max_Abs_Error=float(error[mask].max()),
                              Rows_Within_001=int((error[mask].max(axis=1)<=.01).sum()))
                sr=summary[(summary.Seed==seed)&(summary.Candidate==name)&(summary.Group==group)].iloc[0]
                for key,col in [("Samples","Samples"),("Historical_Matches","Historical_Matches"),("Rows_Within_001","Rows_Within_0.01")]:
                    assert result[key] == sr[col]
                for key in ["Mean_Abs_Error","Max_Abs_Error"]:
                    assert np.isclose(result[key],sr[key],atol=1e-8,rtol=1e-6)
                reproduced.append(result)
            rav = df.iloc[positions[different]]
            counts = rav.speaker_id.value_counts().sort_index()
            assert len(counts)==5 and counts.sum()==48
            for actor,count in counts.items():
                actor_coverage.append(dict(Seed=int(seed),Candidate=name,Speaker_ID=actor,Sample_Count=int(count)))
        e1, e2 = errors_by_name["Earlier"][different],errors_by_name["Continuation"][different]
        counts = [int((e1<e2).sum()),int((e2<e1).sum()),int((e1==e2).sum())]
        assert counts == compare[compare.Seed==seed][["Earlier_Closer","Continuation_Closer","Ties"]].iloc[0].tolist()
        assert counts == [0,48,0]
        per_seed.append(dict(Seed=int(seed),Earlier_Closer=counts[0],Continuation_Closer=counts[1],Ties=counts[2]))
    results = pd.DataFrame(reproduced)
    changed = results[results.Group=="Different RAVDESS"].groupby("Candidate").Historical_Matches.sum().to_dict()
    all_matches = results[results.Group=="All"].groupby("Candidate").Historical_Matches.sum().to_dict()
    assert changed=={"Continuation":144,"Earlier":115} and all_matches=={"Continuation":180,"Earlier":151}
    return {
        "independent_csv_verification_passed": True,
        "checkpoint_fingerprints_match_original_inventory": True,
        "historical_probability_hashes_match_original_csvs": True,
        "all_360_rows_aligned_with_candidate_file_lists_and_original_labels_probabilities": True,
        "all_18_summary_rows_recomputed": True,
        "all_3_split_comparisons_recomputed": True,
        "unique_positions_per_candidate": 60,
        "unique_discriminating_positions": 48,
        "all_five_reconstructed_RAVDESS_test_actors_represented": True,
        "control_predictions_matched_per_candidate_across_seeds": 36,
        "all_matches_across_seeds": {k:int(v) for k,v in all_matches.items()},
        "different_RAVDESS_matches_across_seeds": {k:int(v) for k,v in changed.items()},
        "continuation_closer_across_seeds": 144,
        "earlier_closer_across_seeds": 0,
        "same_48_positions_replayed_across_three_seeds": True,
        "evidence_scope": "Original Set A full-size Wav2Vec checkpoints: 60 selected test positions per seed, not the full test or validation set.",
        "historical_training_membership_verified": False,
        "full_historical_test_csv_recovered": False,
        "independent_verification_reexecuted_inference": False
    }, pd.DataFrame(actor_coverage), results


if __name__ == "__main__":
    report, _, _ = verify()
    print(json.dumps(report, indent=2))
