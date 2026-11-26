"""Turn the trained checkpoint into the files the package ships.

    python scripts/export_onnx.py models/kaggle-v4/tripwire-v0 --out models/onnx

Writes three files into the output folder:

    model.onnx        the model as a graph of operations, 32-bit weights
    model.int8.onnx   the same graph with 8-bit weights (dynamic quantization)
    tokenizer.json    the tokenizer, copied unchanged

After this step nothing needs PyTorch: ONNX Runtime runs the graph and the
`tokenizers` library reads tokenizer.json.
"""

import argparse
import shutil
from pathlib import Path

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForTokenClassification, AutoTokenizer


class LogitsOnly(torch.nn.Module):
    """The exporter records what a module returns; we want the logits alone."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def megabytes(path: Path) -> str:
    return f"{path.stat().st_size / 1e6:.0f} MB"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("checkpoint", help="folder holding config.json and model.safetensors")
    parser.add_argument("--out", default="models/onnx")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    full, small = out / "model.onnx", out / "model.int8.onnx"

    # "eager" attention is the plain implementation, which the exporter can
    # record step by step.
    model = AutoModelForTokenClassification.from_pretrained(
        args.checkpoint, attn_implementation="eager"
    )
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)

    # The exporter runs the model once on this input and records every
    # operation. Two rows of different length, so nothing gets fixed to a
    # batch of one.
    example = tokenizer(
        ["Meeting moved to 3pm.", "Your order has shipped and will arrive on Friday."],
        padding=True,
        return_tensors="pt",
    )
    # Mark both sizes as variable; without this the file would accept only
    # the example's exact shape.
    flexible = {0: "batch", 1: "tokens"}
    with torch.no_grad():
        torch.onnx.export(
            LogitsOnly(model),
            (example["input_ids"], example["attention_mask"]),
            str(full),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={"input_ids": flexible, "attention_mask": flexible, "logits": flexible},
            opset_version=args.opset,
            dynamo=False,
        )
    print(f"exported   {full}  {megabytes(full)}")

    # Dynamic quantization: weights become 8-bit integers now; the scale of
    # the values flowing between layers is worked out per input at run time,
    # so no calibration data is needed.
    # The three settings below were chosen by measurement. With the library's
    # defaults (signed weights, one scale per layer) the model changed its
    # verdict on 20 of 80 test documents; with these, on 1 of 95.
    #   unsigned weights  the form older CPUs multiply without overflow
    #   per_channel       one scale per output row, not one for a whole layer
    #   reduce_range      7 bits, not 8, for the same overflow reason
    quantize_dynamic(
        str(full), str(small), weight_type=QuantType.QUInt8, per_channel=True, reduce_range=True
    )
    print(f"quantized  {small}  {megabytes(small)}")

    shutil.copy(Path(args.checkpoint) / "tokenizer.json", out / "tokenizer.json")
    print(f"copied     {out / 'tokenizer.json'}")


if __name__ == "__main__":
    main()
