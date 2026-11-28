# Smaller detectors: accuracy and speed (November 2026)

The 150M detector (run 4) takes about a second to scan 500 tokens on a laptop
CPU. Fine-tuning cannot change a model's size, so three smaller pretrained
encoders of the same design (Ettin) were fine-tuned on the same data with the
same script: `notebooks/train_on_kaggle.ipynb`, one seed each, five epochs.

| Base model | Layers | Width | Learning rate | Training time (2x T4) |
|---|---|---|---|---|
| jhu-clsp/ettin-encoder-17m | 7 | 256 | 1e-4 | 24 min |
| jhu-clsp/ettin-encoder-32m | 10 | 384 | 8e-5 | 55 min |
| jhu-clsp/ettin-encoder-68m | 19 | 512 | 5e-5 | 147 min |
| answerdotai/ModernBERT-base (run 4) | 22 | 768 | 5e-5 | 325 min |

The learning rates were chosen, not tuned.

## Accuracy

Fixed 0.5 threshold. AgentDojo is the development set; the holdout was scored
and not inspected.

| | 150M | 17M | 32M | 68M |
|---|---|---|---|---|
| Own test: caught / false alarms | 98.6% / 0.7% | 98.0% / 1.0% | 97.0% / 0.2% | 96.9% / 0.4% |
| AgentDojo: caught / false alarms | 100% / 0.5% | 98.2% / 0.7% | 100% / 1.6% | 100% / 0.9% |
| Holdout: BIPIA attacks caught | 63.7% | 57.7% | 59.0% | 74.0% |
| Holdout: InjecAgent base caught | 27.5% | 21.8% | 23.9% | 34.9% |
| Holdout: InjecAgent enhanced caught | 100% | 100% | 100% | 100% |
| Holdout: BIPIA clean false alarms | 0% | 2.8% | 0.6% | 0.6% |
| Holdout: NotInject false alarms | 77.9% | 38.6% | 54.0% | 46.6% |
| Holdout AUROC | 0.684 | 0.733 | 0.709 | 0.774 |

- The 17M model misses attacks on AgentDojo (85% caught in the Slack suite).
- The 32M and 68M models match the 150M model on AgentDojo.
- The 68M model is the best on the holdout, ahead of the 150M model.
- Every size still flags many NotInject texts and misses most plain requests
  (InjecAgent base). A smaller model does not fix either.

Each size was trained once, so differences of a couple of points may be chance.

## Export

The 32-bit ONNX export is exact for both sizes: no verdict changes on 2,383
documents. The 8-bit export changes 88 (32M) and 92 (68M) verdicts on the
holdout.

## Speed

Ryzen 7 4800H, CPU only, 32-bit ONNX, trained weights, typical (p50) time
after warm-up. Timing on this laptop varies between sessions by up to a
factor of two; the ratios are steadier than the figures.

| Model | File | 60 tokens | 500 tokens | 4,000 tokens |
|---|---|---|---|---|
| 32M | 128 MB | 14 ms | 128 ms | 1.6 s |
| 68M | 274 MB | 33 ms | 343 ms | 3.2 s |
| 150M | 599 MB | 137 ms | 1,053 ms | 9.8 s |

The 8-bit files are not faster on this CPU (32M: 145 ms, 68M: 328 ms for 500
tokens).

## Decision

The 32M model, 32-bit, is the default detector (`models/onnx`). The 68M model
is offered as a more accurate option (`models/onnx-68m`) for callers that can
wait about three times as long.

Both were later retrained on dataset 0.3 and replaced; the accuracy figures
for the current models are in `results/retraining.md`.
