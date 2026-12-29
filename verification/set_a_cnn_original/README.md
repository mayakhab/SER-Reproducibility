# Original Set A CNN evidence

The original downloaded final-results archive contains all 21 test prediction
triples (seven sizes × three seeds), 21 training histories, three validation
prediction pairs for size 400, and 21 checkpoints. The size-400 test arrays
use the prefix `test_`; subsequent sizes use `y_`.

All test probabilities and label arrays have been losslessly exported as CSV
with their original sample positions. Validation predicted labels are derived
by argmax of the saved validation probabilities; the original validation labels
and probabilities are preserved. The histories are unchanged. Original file
and checkpoint fingerprints are recorded, but no raw weights or audio are
distributed. No inference or training was rerun.

The 63 per-seed classification metric values, all 42 group mean/sample-SD
values, all 21 best epochs and 21 best validation Macro-F1 values match the
historical records at their documented precision. The exact recomputed
values are separate; the existing original result values are not replaced.

The 1,690 ground-truth label positions are identical across all 21 CNN runs
and class supports match the earlier recovered test split. Position-wise
agreement with its current archived order is 1,508/1,690 (all 1,470 CREMA-D
positions and 38/220 RAVDESS positions). The original sample-filename index
was not recovered with the arrays. The labels alone cannot establish exact
RAVDESS membership or the original row order; no filename mapping is inferred.

Check the evidence with:
```bash
python verification/set_a_cnn_original/verify_saved_cnn.py
```
