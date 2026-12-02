# emotion2vec+ probe pipeline

This pipeline extracts utterance embeddings once, then evaluates probes in the
requested order: linear, SVM, and MLP. All probes use the same five
speaker-independent `GroupKFold` folds by actor. The encoder stays frozen.

## 1. Extract embeddings

Use Python 3.12 in an environment with FunASR, ModelScope, PyTorch, pandas,
NumPy, and tqdm installed. First check a small sample:

```powershell
python scripts/extract_emotion2vec.py --model iic/emotion2vec_plus_base --device cuda:0 --limit 8 --output data/features_emotion2vec_smoke.csv
```

If that succeeds, extract all clips:

```powershell
python scripts/extract_emotion2vec.py --model iic/emotion2vec_plus_base --device cuda:0 --output data/features_emotion2vec.csv
```

For CPU, replace `cuda:0` with `cpu`. Keep the generated CSV with the project;
it contains labels, actor IDs, filenames, and embeddings, but no audio.

## 2. Run the probes

```powershell
python scripts/train_emotion2vec_probes.py --features data/features_emotion2vec.csv
```

The script runs linear logistic regression first, then RBF SVM, then a small MLP.
Scaling is fitted on training actors only. MLP epoch selection uses a
speaker-disjoint validation subset from each training fold. The held-out test
actors do not participate in scaling, fitting, or epoch selection.

This command reports all three probes and does not automatically pick the
highest OOF score as the demo model. That avoids choosing a winner on the same
OOF results used to report performance. After reviewing results, explicitly
refit a chosen probe on the full dataset for a demo artifact:

```powershell
python scripts/train_emotion2vec_probes.py --features data/features_emotion2vec.csv --select-probe linear
```

Replace `linear` with `svm` or `mlp` to save another choice. Treat the resulting
full-data artifact as a demo model; its OOF score remains the estimate of
generalization, not a score measured on that refit.

## 3. Outputs

- `reports/emotion2vec/summary.json`: aggregate out-of-fold metrics
- `reports/emotion2vec/fold_results.csv`: metrics and held-out actors per fold
- `reports/emotion2vec/*_classification_report.txt`: per-class precision/recall/F1
- `reports/emotion2vec/*_confusion_matrix.csv`: out-of-fold confusion matrices
- `reports/emotion2vec/*_oof_predictions.csv`: per-clip out-of-fold predictions
- `models/emotion2vec/best_probe.joblib` or `best_probe.pt`: only created when `--select-probe` is specified

Compare the results to existing models using macro-F1/UAR and the same actor
fold assignment. Previous WavLM results are a one-fold quick run, while RCNN is
a smoke test; both are preliminary until rerun with this protocol.

To try the larger encoder, change `plus_base` to `plus_large` and write to a
different CSV; preserve the CSV and summary from each model separately.
