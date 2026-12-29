"""Verify the recovered original CNN numeric evidence (no audio or weights)."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
LABELS=["angry","disgust","fear","happy","neutral","sad"]
SIZES=[400,800,1200,2000,3000,4000,5402]
SEEDS=[42,123,2026]


def read(path):
    return pd.read_csv(path,float_precision="round_trip")


def verify():
    reference=read(ROOT/"results/set_a/Set_A_per_seed_results.csv")
    aggregate=read(ROOT/"results/set_a/Set_A_aggregate_results.csv")
    saved=read(HERE/"CNN_original_recomputed_per_seed.csv")
    assert len(saved)==21
    comparison=read(HERE/"CNN_original_metric_verification.csv")
    group_comparison=read(HERE/"CNN_original_aggregate_verification.csv")
    assert len(comparison)==63 and len(group_comparison)==42
    historical_y=None
    values=[]
    for size in SIZES:
        for seed in SEEDS:
            frame=read(HERE/"predictions"/f"size{size}_seed{seed}_test_predictions.csv")
            assert len(frame)==1690
            assert np.array_equal(frame.Sample_Index.to_numpy(),np.arange(1690))
            y=frame.True_Label.to_numpy()
            p=frame.Predicted_Label.to_numpy()
            q=frame[[f"Probability_{i}" for i in range(6)]].to_numpy(np.float32)
            assert np.isfinite(q).all() and (q>=0).all() and (q<=1).all()
            assert np.max(np.abs(q.sum(1)-1))<1e-5
            assert np.array_equal(p,q.argmax(1))
            if historical_y is None: historical_y=y
            assert np.array_equal(y,historical_y)
            r=reference[(reference.Model=="CNN")&(reference.Training_Size==size)&(reference.Seed==seed)].iloc[0]
            sr=saved[(saved.Training_Size==size)&(saved.Seed==seed)].iloc[0]
            h=read(HERE/"histories"/f"history_{size}_seed{seed}.csv")
            best=h.loc[h.val_macro_f1.idxmax()]
            assert best.epoch==r.Best_Epoch==sr.Best_Epoch
            assert abs(best.val_macro_f1-r.Best_Val_Macro_F1)<=.00005+1e-12
            metrics={"Accuracy":accuracy_score(y,p),"Macro_F1":f1_score(y,p,average="macro"),
                     "Balanced_Accuracy":balanced_accuracy_score(y,p)}
            for k,v in metrics.items():
                assert abs(v-r[k])<=.00005+1e-12
                assert abs(v-sr[k])<1e-12
                stored=comparison[(comparison.Training_Size==size)&(comparison.Seed==seed)&(comparison.Metric==k)].iloc[0]
                assert abs(v-stored.Original_Array_Recomputed)<1e-12
            values.append(dict(Training_Size=size,Seed=seed,**metrics))
    for size,df in pd.DataFrame(values).groupby("Training_Size"):
        row=aggregate[(aggregate.Model=="CNN")&(aggregate.Training_Size==size)].iloc[0]
        for k in ["Accuracy","Macro_F1","Balanced_Accuracy"]:
            for stat,v in [("Mean",df[k].mean()),("SD",df[k].std(ddof=1))]:
                assert abs(v-row[k+"_"+stat])<=.00005+1e-12
                stored=group_comparison[(group_comparison.Training_Size==size)&(group_comparison.Metric==k)&(group_comparison.Statistic==stat)].iloc[0]
                assert abs(v-stored.Original_Array_Recomputed)<1e-12
    earlier=read(ROOT/"splits/speaker_splits/test.csv")
    expected=earlier.emotion.map(dict(zip(LABELS,range(6)))).to_numpy()
    assert np.array_equal(np.bincount(expected,minlength=6),np.bincount(historical_y,minlength=6))
    assert (historical_y==expected).sum()==1508
    assert np.array_equal(historical_y[:1470],expected[:1470])
    result={"runs":21,"individual_metrics_verified":63,"aggregate_values_verified":42,
            "best_epochs_verified":21,"earlier_label_positions_matching":1508,
            "file_identity_verified":False,"inference_reexecuted":False,
            "training_reexecuted":False}
    return result


if __name__=="__main__":
    print(json.dumps(verify(),indent=2))
