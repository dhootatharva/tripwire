"""Upload the models and the dataset to Hugging Face.

    huggingface-cli login
    python scripts/publish_to_hub.py --user NAME                # show what would be uploaded
    python scripts/publish_to_hub.py --user NAME --upload       # upload, as private repositories
    python scripts/publish_to_hub.py --user NAME --upload --public

Without --upload nothing is sent. Uploads are private unless --public is given,
so the pages can be read before anyone else sees them.

What goes up:

    NAME/tripwire-32m, NAME/tripwire-68m   model.onnx, model.int8.onnx, tokenizer.json, the
                                           trained checkpoint, and release/MODEL_CARD.md
    NAME/tripwire (a dataset)              one JSON-lines file per split and data/DATASET_CARD.md

Needs `pip install huggingface_hub`.
"""

import argparse
import json
import tempfile
from pathlib import Path

CARD = Path("release/MODEL_CARD.md")
DATASET = Path("data/generated/tripwire.jsonl")
DATASET_CARD = Path("data/DATASET_CARD.md")
# size -> (exported folder, trained checkpoint folder)
MODELS = {
    "32m": (Path("models/onnx"), Path("models/kaggle-v5/tripwire-32m")),
    "68m": (Path("models/onnx-68m"), Path("models/kaggle-v5/tripwire-68m")),
}
EXPORTED = ("model.onnx", "model.int8.onnx", "tokenizer.json")
CHECKPOINT = ("model.safetensors", "config.json", "tokenizer_config.json")


def model_card(size: str, user: str) -> str:
    text = CARD.read_text("utf-8")
    for key, value in (("{SIZE_UPPER}", size.upper()), ("{SIZE}", size), ("{USER}", user)):
        text = text.replace(key, value)
    return text


def model_files(size: str) -> dict[str, Path]:
    """Name in the repository -> file on disk."""
    exported, checkpoint = MODELS[size]
    files = {name: exported / name for name in EXPORTED}
    files.update({name: checkpoint / name for name in CHECKPOINT})
    return files


def split_files(folder: Path) -> dict[str, Path]:
    """Write one JSON-lines file per split into `folder`."""
    handles, counts = {}, {}
    with DATASET.open(encoding="utf-8") as lines:
        for line in lines:
            split = json.loads(line)["split"]
            if split not in handles:
                handles[split] = (folder / f"{split}.jsonl").open("w", encoding="utf-8")
            handles[split].write(line)
            counts[split] = counts.get(split, 0) + 1
    for handle in handles.values():
        handle.close()
    for split, count in sorted(counts.items()):
        print(f"    {split}.jsonl  {count:,} examples")
    return {f"{split}.jsonl": folder / f"{split}.jsonl" for split in handles}


def dataset_card() -> str:
    text = DATASET_CARD.read_text("utf-8")
    configs = (
        "configs:\n  - config_name: default\n    data_files:\n"
        "      - split: train\n        path: train.jsonl\n"
        "      - split: validation\n        path: validation.jsonl\n"
        "      - split: test\n        path: test.jsonl\n"
    )
    # The card starts with a metadata block; the split list goes inside it.
    return text.replace("---\n", "---\n" + configs, 1).replace("Not yet published.", "")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--user", required=True, help="Hugging Face user or organisation")
    parser.add_argument("--upload", action="store_true", help="send the files")
    parser.add_argument("--public", action="store_true", help="create public repositories")
    parser.add_argument("--only", choices=["models", "dataset"], help="upload one of the two")
    args = parser.parse_args()

    api = None
    if args.upload:
        from huggingface_hub import HfApi

        api = HfApi()

    def send(repo: str, kind: str, files: dict[str, Path], card: str) -> None:
        print(f"{repo} ({kind}, {'public' if args.public else 'private'})")
        for name, path in files.items():
            if not path.exists():
                raise SystemExit(f"    missing: {path}")
            print(f"    {name}  {path.stat().st_size / 1e6:.1f} MB")
        print("    README.md")
        if api is None:
            return
        api.create_repo(repo, repo_type=kind, private=not args.public, exist_ok=True)
        for name, path in files.items():
            api.upload_file(
                path_or_fileobj=str(path), path_in_repo=name, repo_id=repo, repo_type=kind
            )
        api.upload_file(
            path_or_fileobj=card.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=repo,
            repo_type=kind,
        )

    if args.only != "dataset":
        for size in MODELS:
            send(
                f"{args.user}/tripwire-{size}",
                "model",
                model_files(size),
                model_card(size, args.user),
            )
    if args.only != "models":
        with tempfile.TemporaryDirectory() as folder:
            print("Splitting the dataset:")
            send(f"{args.user}/tripwire", "dataset", split_files(Path(folder)), dataset_card())
    if api is None:
        print("\nNothing was uploaded. Add --upload to send these files.")


if __name__ == "__main__":
    main()
