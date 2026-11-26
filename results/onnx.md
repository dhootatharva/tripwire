# ONNX export: accuracy and speed (November 2026)

Run 4's checkpoint exported with `scripts/export_onnx.py` and scored with
`benchmarks/onnx_check.py`. Machine: Ryzen 7 4800H, 8 cores, CPU only.

## Accuracy against the PyTorch model

Fixed 0.5 threshold. "Changed verdicts" counts documents where the exported
model and the PyTorch model disagree.

| Test | Model | Attacks caught | False alarms | Changed verdicts |
|---|---|---|---|---|
| AgentDojo (1,003) | PyTorch | 100% | 0.5% | |
| | ONNX 32-bit | 100% | 0.5% | 0 |
| | ONNX 8-bit | 99.6% | 0.2% | 3 |
| Holdout (1,380) | PyTorch | 63.5% | 51.1% | |
| | ONNX 32-bit | 63.5% | 51.1% | 0 |
| | ONNX 8-bit | 55.4% | 42.6% | 122 |

The 32-bit export is exact. The 8-bit model is close where scores are far
from the threshold (AgentDojo) and changes 9% of verdicts where many scores
sit near it (holdout). The 8-bit settings (unsigned weights, per channel,
reduced range) were the best of eight tried; the library defaults changed 20
of 80 verdicts in a first check.

## Speed

Typical (p50) and slow (p95) time for one scan, after warm-up. The 8-bit
figures were measured with default quantization settings.

| Input | 32-bit p50 | 32-bit p95 | 8-bit p50 | 8-bit p95 |
|---|---|---|---|---|
| 60 tokens | 137 ms | 146 ms | 114 ms | 126 ms |
| 500 tokens | 1,053 ms | 1,115 ms | 786 ms | 960 ms |
| 4,000 tokens, 9 windows | 9.8 s | 10.4 s | 7.3 s | 7.6 s |

PyTorch takes 1.2 to 1.4 s for 500 tokens on the same machine, so the time is
the cost of a 22-layer model on a laptop CPU, not of the export.

## Decision

The 32-bit model is the default. Quantization gives about 1.3 times the speed
on this CPU and a quarter of the size, at a cost in accuracy that is not worth
it. A faster detector needs a smaller model or a GPU.
