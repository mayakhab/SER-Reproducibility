# Nonmatching LSTM candidate — not final results

These two recovered CSVs contain 21 LSTM runs, with maximum recorded best
epoch 20. Their own 42 aggregate mean and sample-SD values are internally
consistent. However, only two per-seed rows have both Macro-F1 and balanced
accuracy matching the final historical 35-epoch experiment at four decimals;
the other 19 fail that comparison. The two matching rounded pairs do not
independently establish the identity of those final runs or their accuracies.

The final historical LSTM table remains unchanged. None of the candidate
accuracies are substituted into the final results. This directory documents
the rejection of a nonmatching file, not a new experiment or a replacement
result table. The 63 missing final individual accuracies remain missing.
