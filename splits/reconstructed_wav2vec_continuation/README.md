# Reconstructed continuation subsets
The recovered continuation source sorts by corpus/filename sample key before sampling
and after each backwards stratified selection at seed 42. These lists reconstruct
that algorithm with the recovered full metadata. They are not recovered historical
CSV files and the historical library versions are not fully established.
Only 3000, 4000, and 5402 were trained in the continuation session; the smaller
lists are algorithm outputs, not evidence of the earlier small-budget experiments.
The reconstruction uses a fresh RNG for each corpus, whereas the earlier source shares one RNG.
It therefore assigns RAVDESS speakers differently even though split counts match.
The reconstruction matches the recorded corpus and emotion counts and the sorted
validation/test label sequences match the recovered predictions. Both earlier and reconstructed split label sequences match; they cannot
identify which RAVDESS files were actually evaluated. Exact historical assignments
remain unverified. Do not infer identical test membership from these counts.

Subsequent live checkpoint replay provides additional evidence for the
reconstructed test list at 60 selected positions across all three original
full-size seeds. These include 48 RAVDESS positions from all five
reconstructed test actors and 12 identical CREMA-D controls.
All 180 continuation predictions matched historical predictions. This
supports the sampled test membership only; the full test/validation
lists and original training manifests remain reconstructions.
See verification/set_a_wav2vec_continuation/replay/README.md.
