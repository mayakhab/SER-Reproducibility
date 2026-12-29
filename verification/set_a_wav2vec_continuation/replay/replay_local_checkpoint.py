"""Re-run the selected original Wav2Vec checkpoint audit on private local inputs.

The original Colab procedure was exercised on a Tesla T4 for all three seeds.
This standalone adaptation uses the same selection and inference settings.
It requires the user to supply the 8498-row waveform cache, its matching index,
and the three original checkpoint files. It never saves or exports audio.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
from verify_saved_replay import (
    HERE, REFERENCE, SEEDS, LABELS, candidates, read_csv, probability_hash
)


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="New output directory; existing evidence is never overwritten.")
    parser.add_argument("--model-config", default="facebook/wav2vec2-base",
                        help="Pretrained model ID or local config and feature-extractor directory.")
    args = parser.parse_args()

    import torch
    import transformers
    from transformers import AutoFeatureExtractor, Wav2Vec2Config, Wav2Vec2ForSequenceClassification

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the original FP16 replay protocol.")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    by_name, positions = candidates()
    wave_index = read_csv(args.index)
    waves = np.load(args.cache, mmap_mode="r", allow_pickle=False)
    assert waves.shape == (8498, 64000) and waves.dtype == np.float32
    assert len(wave_index)==8498 and not wave_index.filename.duplicated().any()
    idx_col = next((c for c in ["wave_index","cache_index","index","idx"]
                    if c in wave_index.columns), None)
    assert idx_col is not None
    assert np.array_equal(np.sort(wave_index[idx_col].astype(int)), np.arange(8498))
    lookup = dict(zip(wave_index.filename, wave_index[idx_col].astype(int)))
    selected = {k:df.iloc[positions].reset_index(drop=True) for k,df in by_name.items()}
    different = selected["Earlier"].filename.to_numpy() != selected["Continuation"].filename.to_numpy()
    assert different.sum()==48
    labels=selected["Earlier"].emotion.map(LABELS.index).to_numpy()
    assert np.array_equal(labels,selected["Continuation"].emotion.map(LABELS.index))
    extractor = AutoFeatureExtractor.from_pretrained(args.model_config)
    config = Wav2Vec2Config.from_pretrained(
        args.model_config, num_labels=6,
        label2id={e:i for i,e in enumerate(LABELS)}, id2label=dict(enumerate(LABELS))
    )
    model = Wav2Vec2ForSequenceClassification(config).to(device).eval()
    historical_meta = json.loads((HERE/"Replay_metadata.json").read_text())
    rows, summary, comparisons = [], [], []
    for seed in SEEDS:
        ckpt = args.checkpoint_dir/f"size5402_seed{seed}_model.pt"
        assert file_hash(ckpt)==historical_meta["Checkpoint_SHA256"][str(seed)]
        state=torch.load(ckpt,map_location="cpu",weights_only=True)
        model.load_state_dict(state,strict=True)
        del state
        original=read_csv(REFERENCE/f"size5402_seed{seed}_test_predictions.csv")
        ref_all=original[[f"Probability_{j}" for j in range(6)]].to_numpy(np.float32)
        assert probability_hash(ref_all)==historical_meta["Historical_Probability_SHA256"][str(seed)]
        target=ref_all[positions]
        ref_pred=original.Predicted_Label.to_numpy()[positions]
        assert np.array_equal(labels,original.True_Label.to_numpy()[positions])
        candidate_errors={}
        for name, frame in selected.items():
            probs=[]
            with torch.inference_mode():
                for offset in range(0,len(frame),4):
                    batch=[np.array(waves[lookup[f]],dtype=np.float32,copy=True)
                           for f in frame.filename.iloc[offset:offset+4]]
                    assert np.isfinite(batch).all()
                    inp=extractor(batch,sampling_rate=16000,padding=True,
                                  return_attention_mask=False,return_tensors="pt")
                    with torch.autocast(device_type="cuda",dtype=torch.float16):
                        logits=model(input_values=inp["input_values"].to(device)).logits
                    probs.append(torch.softmax(logits,dim=1).float().cpu().numpy())
            p=np.concatenate(probs)
            error=np.abs(p-target)
            candidate_errors[name]=error.mean(axis=1)
            assert p.shape==(60,6) and np.isfinite(p).all()
            for group,mask in [("CREMA Control",~different),("Different RAVDESS",different),
                               ("All",np.ones(len(positions),bool))]:
                summary.append(dict(Seed=seed,Candidate=name,Group=group,Samples=int(mask.sum()),
                                    Historical_Matches=int((p.argmax(1)[mask]==ref_pred[mask]).sum()),
                                    Mean_Abs_Error=float(error[mask].mean()),
                                    Max_Abs_Error=float(error[mask].max()),
                                    **{"Rows_Within_0.01":int((error[mask].max(1)<=.01).sum())}))
            for i,pos in enumerate(positions):
                rows.append(dict(Seed=seed,Candidate=name,Historical_Position=int(pos),
                                 Filename=frame.filename.iloc[i],Different_Input=bool(different[i]),
                                 True_Label=int(labels[i]),Historical_Prediction=int(ref_pred[i]),
                                 Replay_Prediction=int(p[i].argmax()),
                                 Mean_Abs_Error=float(error[i].mean()),Max_Abs_Error=float(error[i].max()),
                                 **{f"Historical_P_{j}":float(target[i,j]) for j in range(6)},
                                 **{f"Replay_P_{j}":float(p[i,j]) for j in range(6)}))
        ea,eb=candidate_errors["Earlier"][different],candidate_errors["Continuation"][different]
        comparisons.append(dict(Seed=seed,Different_Samples=int(different.sum()),
                                Earlier_Closer=int((ea<eb).sum()),Continuation_Closer=int((eb<ea).sum()),
                                Ties=int((ea==eb).sum())))
    pd.DataFrame(rows).to_csv(args.output_dir/"Replay_details.csv",index=False)
    pd.DataFrame(summary).to_csv(args.output_dir/"Replay_summary.csv",index=False)
    pd.DataFrame(comparisons).to_csv(args.output_dir/"Split_comparison.csv",index=False)
    meta={
        "Run_Set":"A","Training_Size":5402,"Seeds":list(SEEDS),
        "Samples_Per_Candidate_Per_Seed":60,"Different_RAVDESS_Samples":48,
        "CREMA_Control_Samples":12,"Checkpoint_SHA256":historical_meta["Checkpoint_SHA256"],
        "Historical_Probability_SHA256":historical_meta["Historical_Probability_SHA256"],
        "Cache_Index_SHA256":file_hash(args.index),"Device":"cuda",
        "GPU":torch.cuda.get_device_name(0),"PyTorch":str(torch.__version__),
        "Transformers":transformers.__version__,"Batch_Size":4,"Full_Test_Replayed":False,
        "Training_Performed":False,"Audio_Included":False,"Weights_Included":False
    }
    (args.output_dir/"Replay_metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(pd.DataFrame(summary).to_string(index=False))
    print(pd.DataFrame(comparisons).to_string(index=False))


if __name__=="__main__":
    main()
