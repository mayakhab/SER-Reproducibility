# Speech Emotion Recognition — Reproducibility Materials

This anonymous repository accompanies a study comparing
five speech emotion recognition architectures:

- CNN
- LSTM
- CNN-LSTM
- Transformer
- Wav2Vec 2.0

## Repository contents

| Directory | Contents |
|---|---|
| configs | Set A and Set B training configurations |
| splits | Speaker-disjoint splits and training subsets |
| models | Recovered Set B model architectures |
| preprocessing | Portable waveform and log-Mel extraction |
| evaluation | Classification and calibration utilities |
| benchmarks | CPU and CUDA timing utilities |
| training | Historical training source inventory |
| source_archive | Recovered historical source code |
| results | Experimental results |
| verification | Numerical verification evidence |

## Experimental run sets

Set A contains the original experiments across seven
training sizes: 400, 800, 1200, 2000, 3000, 4000 and 5402.

Set B contains the second full-size experiments used
for the extended calibration and MELD evaluation.

Both sets use training seeds 42, 123 and 2026.

The two experimental sets must not be combined.

## Datasets

CREMA-D and RAVDESS were used for the in-domain task.

The earlier recovered partitions and the reconstructed continuation partitions have the same counts, but RAVDESS speaker assignments differ in the source-derived reconstruction:

| Split | Samples | Speakers |
|---|---:|---:|
| Training | 5402 | 73 |
| Validation | 1406 | 19 |
| Test | 1690 | 23 |

MELD is used exclusively for external evaluation.

The surprise category is excluded, leaving 2329 clips.

No dataset audio or model weights are distributed.

Users must obtain the datasets independently from
their official distribution sources.

## Installation

Create an isolated Python environment and install
the dependencies:

```bash
pip install -r requirements.txt
```

The requirements-tested.txt file records the versions
present in the verification environment. It is not
a complete historical environment lockfile.

The tested PyTorch CPU build may require installation
from the appropriate PyTorch package index.

## Runtime verification

From the repository root:

```bash
python smoke_test.py --device cpu
```

For a CUDA-enabled installation:

```bash
python smoke_test.py --device cuda
```

The CPU test was executed successfully.
CUDA execution of the portable smoke tests was not tested. A separate
original Wav2Vec checkpoint spot replay was executed on a Tesla T4.

## Preprocessing

Extract features from a locally available audio file:

```bash
python extract_features.py --audio sample.wav --mode training --output features.npz
```

For the historical MELD preprocessing convention:

```bash
python extract_features.py --audio sample.wav --mode meld --output features.npz
```

The training and MELD log-Mel normalization epsilon values
are preserved separately for historical fidelity.

## Evaluation

Evaluate locally available saved logits and labels:

```bash
python evaluate_logits.py --logits logits.npy --labels labels.npy --output metrics.json
```

Fit temperature on validation data only:

```bash
python evaluate_logits.py --logits test_logits.npy --labels test_labels.npy --validation-logits validation_logits.npy --validation-labels validation_labels.npy --output calibrated_metrics.json
```

Logits must have shape N x 6. Labels must be integer
class IDs in the following order:

0 angry
1 disgust
2 fear
3 happy
4 neutral
5 sad

## Historical training code

The source_archive directory contains path-sanitized copies of
recovered historical notebook source cells, not byte-identical originals.

Environment-specific paths were replaced with generic
workspace paths and Colab mounting commands omitted.

The archive expects locally prepared caches, indices and checkpoints
in the generic workspace layout. The included CSVs do not automatically
create that layout. Some legacy remapping routines require manual adaptation.

The training source inventory identifies candidate
source sequences for each model and run set.

These historical cells may require additional notebook
state, dataset paths and dependencies.

Standalone historical training has not been verified. The archived MELD code now includes recovered historical download, audio extraction and Wav2Vec inference source.
The evaluation entry point operates on user-supplied logits; it does not
regenerate the logits from video.

## Verification results

- 5 model architectures passed synthetic forward tests.
- 100 feature-cache comparisons passed.
- 183 historical metric comparisons passed.
- 34935 MELD predictions were reproduced from saved logits.
- 15 validation temperature fits matched historical values.
- 40 CPU statistics were reproduced from 1000 measurements.
- 10 integrated CPU runtime tests passed in the earlier verification environment.
- 90 metric values were independently recomputed from the 30 saved
  confusion-count matrices in this package; all matched.

These checks do not constitute full experimental
retraining or a complete repetition of MELD inference.

## Benchmark provenance

The recovered historical CPU results in this repository
come from two-thread benchmark sessions.

They must not be identified as the four-thread Windows
workstation results reported in the manuscript.

The historical GPU benchmark source-to-result association
has not been independently established.

## Limitations

See LIMITATIONS.md for unresolved historical evidence.

Missing experimental values have not been imputed.
Reconstructed subsets are not presented as recovered
original compact-model subsets.

This package is a candidate for anonymous review.
A second package-wide text and path inspection found no detected author
identifiers, email addresses, private Drive paths or secret-shaped strings
after targeted path cleanup. This was not a guarantee of anonymity.
Release approval and anonymous mirror verification remain pending.


## Historical MELD extraction evidence

The original notebook explicitly resampled audio to 16 kHz,
converted it to mono and retained at most four seconds using FFmpeg.

The saved historical execution output reports all 2,329 expected
WAV files present, no missing files and zero conversion errors.

The original extraction code and the recovered Wav2Vec MELD inference
source are included in source_archive.

The historical source was not re-executed during this recovery.
Original videos are unavailable locally, so a new direct
video-to-WAV waveform comparison was not performed.

See verification/meld/Historical_audio_conversion_evidence.json.
The current per-clip integrity and checkpoint fingerprint inventories
are provided in the same directory. The original experimental checkpoint
hashes are unavailable, so the current fingerprints alone do not prove
historical byte identity.

## Evidence availability

- The verified historical Wav2Vec training subsets are in
  splits/historical_wav2vec2. The separately reconstructed subsets in
  splits/reconstructed_unverified are not confirmed historical compact
  subsets. Fixed membership across seeds is supported by the code
  but historical per-run subset hashes were unavailable.
  The original continuation source uses a different initial and intermediate
  row ordering. Its separately reconstructed lists are in
  splits/reconstructed_wav2vec_continuation; actual original continuation CSVs
  are unavailable. Cross-budget nesting of the published earlier and
  continuation runs is not independently established.
- Set A contains 105 candidate model-size-seed rows. All Macro-F1 and
  balanced-accuracy values are available, but 63 accuracy fields remain
  missing. The nine original Wav2Vec continuation runs at 3,000,
  4,000 and 5,402 were recovered and independently verified.
  Use results/set_a/Set_A_per_seed_results.csv and Set_A_aggregate_results.csv;
  earlier_recovery preserves superseded candidate values. See
  verification/Set_A_final_recovery_status.json.
- Set B contains 15 complete classification records, with calibration
  and MELD results preserved separately.
- The 195-file predecessor was extended with the two MELD audit
  inventories and the Set A recovery status; the final package review
  independently checked these records without rerunning training or
  inference. See verification/Final_package_review.json.

For reviewer use, this is a documented evidence package, not a claim
that every original run can be reproduced end-to-end.

## Recovered original Wav2Vec continuation evidence

The nine original model-size-seed runs at 3000, 4000 and 5402 are
verified against the recovered result CSV and prediction probabilities.
The full-size results match the manuscript Table 4, and validation-only
temperature scaling reproduces Table 5. Probability CSVs preserve original
FP16-quantized values represented in float32; no values were altered.
The current three original full-size checkpoint fingerprints are included
without model weights. Earlier recovery records are historical snapshots.
See verification/set_a_wav2vec_continuation and results/set_a/calibration.
Historical continuation source files are in
source_archive/training/wav2vec_A/continuation.

**Cross-model comparability caveat:** the earlier source uses one
seeded RNG across corpora, whereas the continuation resets it for each
corpus. Applying both algorithms to the recovered metadata reproduces
the earlier assignments and gives different RAVDESS assignments in the
continuation reconstruction (9/15 train, 1/4 validation, 1/5 test
speakers shared). Across both corpora, 5138/5402 train, 1274/1406
validation and 1514/1690 test files are shared. Both sorted held-out
label sequences match the saved predictions; labels alone cannot disambiguate
the original file identities. Actual continuation CSVs are unavailable.
Do not claim identical cross-model held-out splits or nested membership
across sessions. See the Continuation_speaker_split_comparison.csv audit.

### Live original-checkpoint split replay

A separate CUDA/Tesla T4 replay tested 60 selected test positions per
candidate, for each of the three original full-size checkpoints.
The continuation reconstruction matched 180/180 historical predictions,
versus 151/180 for the earlier candidate. Among the 48 different RAVDESS
positions repeated across the three seeds, continuation was closer to
the original probability vectors on all 144 comparisons, with
144/144 prediction matches. Both candidates matched all 36 control
predictions. All five reconstructed RAVDESS test actors were represented.

Independent checks reproduced every saved summary from the 360 evidence
rows. This demonstrates a test membership difference at the sampled
positions across the original full-size seeds, and supports the
continuation reconstruction. It does not recover the entire original
test or validation CSV or the original training manifests. There was no
retraining. See verification/set_a_wav2vec_continuation/replay/README.md.

Historical results are retained, but cross-session comparisons must be
qualified and any correction agreed before release. Release remains on
hold pending coauthor review.

## Recovered original CNN evidence

An additional local archive contains all 21 original CNN test prediction
triples, the training histories and checkpoint fingerprints. The saved
arrays reproduce all 63 individual classification metrics, all 42 aggregate
mean/sample-SD values, and all 21 best epochs at the logged precision.
No original result value was replaced. The exact recomputed metrics and
lossless CSV representations of the saved arrays are in
verification/set_a_cnn_original. All 21 true-label arrays agree; class
supports match the earlier split, but the exact historical RAVDESS file
order and file identities are not recovered (1,508/1,690 labels align by
position, including all 1,470 CREMA-D positions).

Two recovered LSTM CSVs are a nonmatching candidate, not the final 35-epoch
result set. Only two of 21 rounded Macro-F1/BA pairs match; neither provides
independent identity proof. No candidate accuracy was substituted.
See verification/set_a_lstm_candidate_review. The 63 missing individual
accuracies remain unavailable.
