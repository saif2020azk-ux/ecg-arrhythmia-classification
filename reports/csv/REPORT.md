# ECG experiment results

Protocol: **supplied CSV test split; stratified beat-level validation; patient independence unverified**.

Seed: 42. Train: 70,043; validation: 17,511; test: 21,892.
Dataset SHA-256: `7b8b62a6b9292af2b97f1dcd7a101f984ef2e893e36a738b38843d919848ec31`.

Checkpoints and ensemble weights were selected using validation data only. Test results are descriptive; do not use them to tune this experiment.

| Model | Validation macro F1 | Test accuracy | Test macro F1 |
|---|---:|---:|---:|
| cnn | 0.8317 | 0.9591 | 0.8223 |
| random_forest | 0.8965 | 0.9746 | 0.8855 |
| xgboost | 0.8525 | 0.9647 | 0.8497 |
| soft_voting | 0.9004 | 0.9771 | 0.8989 |
| weighted_voting | 0.8997 | 0.9773 | 0.8995 |
| majority_baseline | — | 0.8276 | 0.1811 |

Validation-selected model: **soft_voting**. The Streamlit app serves the CNN checkpoint.

## Per-class test recall

| Model | N | S | V | F | Q |
|---|---:|---:|---:|---:|---:|
| cnn | 0.9796 | 0.4910 | 0.8854 | 0.6914 | 0.9838 |
| random_forest | 0.9870 | 0.7392 | 0.9406 | 0.7654 | 0.9683 |
| xgboost | 0.9699 | 0.8058 | 0.9565 | 0.8642 | 0.9789 |
| soft_voting | 0.9875 | 0.7338 | 0.9434 | 0.8395 | 0.9882 |
| weighted_voting | 0.9877 | 0.7356 | 0.9427 | 0.8395 | 0.9888 |
| majority_baseline | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

Full per-class precision, recall, F1, support, and confusion matrices are in the accompanying JSON and PNG files.

## Limitations

- Single prespecified split and seed; no confidence intervals or external validation.
- Rare-class results can be unstable. Macro F1 always averages all five labels; a class absent from a partition receives zero F1. Check supports before interpreting it.
- Softmax and tree probabilities are uncalibrated model scores.
- Morphology features are statistical descriptors, not validated QRS-duration estimates.
- No clinical validation; educational research only.
- CSV files omit patient IDs and neighboring-beat timing. Patient independence is unverified; R–R features are unavailable. These results do not demonstrate generalization to unseen patients.

![Learning curves](learning_curves.png)

![CNN confusion matrix](cnn_confusion_matrix.png)
