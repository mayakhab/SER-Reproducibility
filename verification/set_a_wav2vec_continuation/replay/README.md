# Original Wav2Vec split-replay evidence

This audit addresses the original Set A continuation sessions, not Set B or MELD.
The three original full-size checkpoint files were identified by their recorded
SHA-256 fingerprints. On a Tesla T4, the original batch size (4), waveform feature
extractor, CUDA FP16 inference and softmax were used to replay two candidate test
lists. The private 8498-row waveform cache was indexed by filename. The comparison
used the original, unmodified historical probabilities.

The same 60 historical positions were selected for each candidate and seed:
12 identical CREMA-D controls and 48 different RAVDESS inputs. The selected
RAVDESS inputs cover all five test actors in each reconstructed candidate list.
The positions were sampled in complete batches, not chosen by prediction outcomes.

| Candidate | All historical prediction matches | Different RAVDESS matches | Closer to historical probabilities on different RAVDESS rows |
| --- | ---: | ---: | ---: |
| Earlier | 151/180 | 115/144 | 0/144 |
| Continuation reconstruction | 180/180 | 144/144 | 144/144 |

Both candidates matched all 36 control predictions (12 per seed). All 180
continuation replay probability vectors were within 0.01 maximum component
difference of the corresponding historical probability vectors. The 144
discriminating comparisons represent 48 repeated positions across three seeds,
not 144 unique utterances.

The reconstructed continuation test membership is supported for the sampled
positions across all three original full-size checkpoints. The earlier test
membership is incompatible with the observed replay on these rows. The source
algorithms produce different RAVDESS speaker allocations. This is evidence of
a cross-session test-set difference, not evidence of train/test leakage within
either session. The complete historical continuation CSVs, the validation
membership, and training membership at every size have not been recovered.
Do not claim exact full historical membership or identical cross-model test sets.

## Evidence files

- Replay_details.csv, Replay_summary.csv, Split_comparison.csv and
  Replay_metadata.json: original exported Colab evidence, unchanged.
- Independent_replay_verification.json: independent checks of the exported
  records against original historical predictions, checkpoint fingerprint
  inventories and candidate lists; no inference re-executed in this check.
- Replay_actor_coverage.csv and Independent_recomputed_replay_summary.csv:
  independently derived evidence.
- verify_saved_replay.py: verifies the evidence without audio or weights.
- replay_local_checkpoint.py: portable adaptation of the successful Colab
  procedure, requiring private local input cache, index and original weights.
  Its syntax and CLI help were checked; the standalone adaptation itself
  has not been independently executed using model weights.

Run from the repository root to check the saved evidence:

```bash
python verification/set_a_wav2vec_continuation/replay/verify_saved_replay.py
```

To repeat the live audit on a CUDA system, supply your own privately held
matching cache, index and original checkpoints:

```bash
python verification/set_a_wav2vec_continuation/replay/replay_local_checkpoint.py \
  --cache /local/cache/wav2vec_waveforms.npy \
  --index /local/cache/wav2vec_waveform_index.csv \
  --checkpoint-dir /local/checkpoints \
  --output-dir ./new_replay_evidence
```

The commands do not train models or export audio. The private replay input
package and the original weights are not distributed.

## Required scientific decision before release

The historical Table 4 and Table 5 numeric results remain verified. However,
their common-split interpretation is not supported. Before making a new
fair-comparison claim, agree on one immutable speaker-disjoint split and
one set of nested training manifests, verify the earlier runs' provenance,
and retrain affected runs on the agreed split as needed. A first proposed
scope is the nine continuation model-size-seed runs (3000, 4000, 5402 x 3),
with further retraining or explicit qualification if the earlier runs'
membership cannot be established. Merely applying existing continuation
checkpoints to the earlier test set may evaluate actors assigned to
training by the continuation source, so it is not an adequate correction.
Preserve the historical numbers and clearly label any new experiments.
No new training has been performed and no release is approved.
