# Compact 1D ResNet: completed training experiment

This experiment trains a deep residual neural network on prepared single-heartbeat waveforms. All numbers below describe validation data, used for checkpoint selection. ResNet test inference and evaluation were deferred. These validation scores are not an independent test estimate or patient-photo accuracy.

This is the historical first ResNet run, selected at epoch 18 with 94.83% validation accuracy and 0.8249 validation macro F1. The app has subsequently switched to `models/deep/resnet1d_tuned_mps_seed42/resnet1d.pt`. The original training artifacts below are preserved. A later frozen benchmark for these original weights is recorded separately in `benchmark/manifest.json` (94.42% accuracy, 0.8212 macro F1); it does not change this run's original validation-only training protocol.

## Architecture and training

- Architecture: `resnet1d`, version 1; 44,629 trainable parameters.
- Input: `(batch, 1, 187)`; five logits in N, S, V, F, Q order.
- Stem: 16 channels, kernel 7. Three two-convolution residual blocks: 16/32/64 channels, kernel 5, strides 1/2/2, BatchNorm/ReLU and identity/projected shortcuts.
- Head: global average pooling, dropout 0.3, five-class linear layer.
- Adam, learning rate 0.001, batch size 256, training-derived inverse-frequency class weights, seed 42, at most 20 epochs, patience 6.
- Completed epochs: 20; selected epoch: 18; device: cpu; elapsed: 999.7 seconds.
- The original CNN training and validation rows were reused after checking their dataset hash and exact partition indices.
- Training beats: 70,043; validation beats: 17,511.
- Dataset SHA-256: `7b8b62a6b9292af2b97f1dcd7a101f984ef2e893e36a738b38843d919848ec31`.

## Validation comparison

| Model | Validation accuracy | Validation macro F1 | Selected epoch |
|---|---:|---:|---:|
| Existing 1D CNN | 96.20% | 0.8317 | 14 |
| Compact 1D ResNet | 94.83% | 0.8249 | 18 |

This is an architectural comparison, not an isolated test of shortcut connections: channel widths, layer arrangement, and parameter counts also differ. A single seed does not establish a reliable improvement across runs.

## Per-class validation results

| Class | Support | CNN recall | ResNet recall | CNN F1 | ResNet F1 |
|---|---:|---:|---:|---:|---:|
| N | 14,494 | 98.10% | 94.69% | 0.9794 | 0.9693 |
| S | 445 | 50.79% | 86.74% | 0.6278 | 0.5594 |
| V | 1,158 | 89.38% | 96.20% | 0.9151 | 0.9165 |
| F | 128 | 71.88% | 82.81% | 0.7077 | 0.6928 |
| Q | 1,286 | 99.07% | 99.22% | 0.9286 | 0.9865 |

## Scope and next steps

- Select architecture and hyperparameters using validation metrics; use the saved checkpoint for a separately recorded benchmark evaluation after the experiment is frozen.
- The existing CSV test set has already been inspected. It must not be described as a pristine final holdout.
- CSVs omit patient IDs. This experiment does not establish patient independence; a separate raw-recording grouped evaluation is required for that question.
- This original ResNet has been superseded in the app by the tuned configuration. Original CNN test accuracy 95.91% belongs to the CNN; separately recorded frozen ResNet benchmark scores are in their corresponding benchmark folders.
- Automatic photo conversion remains an experimental input path. Neither these validation results nor selected teacher demo images measure patient-photo accuracy.

## Reproduce

Use a new, empty output directory:

```bash
.venv/bin/python -B 02_train_cnn.py --architecture resnet1d --split-from models/csv --output models/deep/resnet1d_run2 --epochs 20 --patience 6 --device cpu --validation-only
```

![Learning curves](learning_curves.png)

![Validation confusion matrix](resnet1d_validation_confusion_matrix.png)
