# Reproducibility Limitations

## Set A

- 63 individual accuracy values remain unavailable. Two newly recovered
  LSTM candidate CSVs do not match the final historical runs and were not
  used to fill any gaps.
- All 21 original CNN predictions and training histories have been recovered;
  the numeric results match. Exact historical test file mapping is unavailable,
  and the recovered RAVDESS label order differs from the earlier archived order.
- All 105 individual Macro-F1 values and all 105
  balanced accuracy values were recovered.
- Aggregate statistics are available for all 35
  model-size combinations.
- The numeric Wav2Vec discrepancy is resolved: the original nine
  continuation runs and their full-size calibration were recovered and
  verified. Earlier candidate values are archived separately.
- Original compact-model subset membership is unverified.
- Original compact-model subset files were not recovered.
- Exact historical preprocessing cache identity and
  software environments are not fully established.

## Set B and MELD

- Classification and calibration metrics were verified
  against saved historical logits.
- All 15 model-seed combinations were included.
- Live spot tests used 18 MELD clips and 10 CREMA-D
  neutral clips.
- The original MELD video-to-WAV comparison remains pending.
- Historical checkpoint hashes are unavailable for
  independent identity comparison. The 15 current Set B checkpoint
  fingerprints and 2,329 per-clip audio integrity records are included
  in verification/meld. These are current audit records, not hashes
  captured at the time of the original experiments.
- Full MELD inference was not repeated.
- Training and MELD log-Mel normalization epsilon values differ
  slightly (1e-8 versus 1e-6); the numerical effect was measured.
  The recovered Wav2Vec evaluator applies the same 1e-7 waveform
  normalization epsilon to both datasets.

## Benchmarks

- Recovered CPU results were obtained in two-thread
  sessions and are not the manuscript's four-thread
  Windows workstation measurements.
- End-to-end timing boundaries differ between the
  compact models and Wav2Vec.
- Historical GPU provenance remains unverified.
- CUDA execution of the portable benchmark was not tested. A separate
  original-checkpoint spot replay on a Tesla T4 succeeded.

## Source code

- Portable utilities passed CPU runtime tests.
- Historical training cells are not certified as
  standalone executable training scripts.
- Historical environment paths were sanitized. Some original path-mapping
  behavior cannot be reproduced from the sanitized archives alone.
- Original MELD video extraction and Wav2Vec inference sources have been recovered.
  Standalone execution of those historical sources has not been verified.
- No experimental retraining was performed.

## Publication

- No dataset audio or model weights are distributed.
- Missing results have not been fabricated or imputed.
- Final manuscript reconciliation remains necessary. For the MELD table,
  direct three-decimal rounding of saved metrics gives CNN balanced
  accuracy SD 0.003 and LSTM accuracy SD 0.008, rather than 0.004 and 0.009.
  The saved Wav2Vec MELD confusion matrix matches the alternative
  manuscript version that includes it as Table 9 (36/36 cells).
  The version without that table numbers the Windows CPU table as Table 9.
  See verification/evaluation/MELD_table8_direct_rounding.csv and
  verification/evaluation/MELD_wav2vec_confusion_percent.csv.
- Automated privacy checks do not replace manual review.

## Cross-session split caveat

- Actual continuation subset CSVs are unavailable. The recovered source
  sorts before and after sampling; reconstructed lists are separate
  from historical Wav2Vec archives and compact candidates.
- The earlier source shares one seeded RNG across corpora while the
  continuation resets it per corpus. Their reconstructed RAVDESS speaker
  assignments differ (9/15 train, 1/4 validation, 1/5 test shared).
  Both reconstructions match held-out label sequences, so labels alone
  do not identify the actual file list. Subsequent CUDA checkpoint replay
  distinguished the two candidate test memberships for 48 RAVDESS
  positions across all three original full-size seeds. The continuation
  reconstruction matched 144/144 different-input prediction comparisons,
  and was closer in probability space on all 144. This demonstrates
  differing test membership at those positions, not exact full historical
  test, validation or training membership. Do not assert identical
  held-out sets or nested membership across sessions.
- Coauthor review of the discrepancy is required before release.
