#!/usr/bin/env python3
"""Extract Gemma 4's language model into a text-only HF checkpoint."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file


SOURCE_PREFIX = "model.language_model."
TOKENIZER_FILES = (
    "chat_template.jinja",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = args.source.resolve()
    destination = args.destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)

    with (source / "config.json").open() as handle:
        full_config = json.load(handle)

    text_config = dict(full_config["text_config"])
    text_config["architectures"] = ["Gemma4ForCausalLM"]
    text_config["transformers_version"] = full_config.get("transformers_version")
    with (destination / "config.json").open("w") as handle:
        json.dump(text_config, handle, indent=2, sort_keys=True)
        handle.write("\n")

    tensors = {}
    with safe_open(source / "model.safetensors", framework="pt", device="cpu") as checkpoint:
        for source_name in checkpoint.keys():
            if not source_name.startswith(SOURCE_PREFIX):
                continue
            destination_name = "model." + source_name.removeprefix(SOURCE_PREFIX)
            tensors[destination_name] = checkpoint.get_tensor(source_name)

    if not tensors:
        raise RuntimeError(f"No weights with prefix {SOURCE_PREFIX!r} found in {source}")

    save_file(
        tensors,
        destination / "model.safetensors",
        metadata={"format": "pt", "source": str(source)},
    )

    for filename in TOKENIZER_FILES:
        source_file = source / filename
        if source_file.exists():
            shutil.copy2(source_file, destination / filename)

    print(f"Wrote {len(tensors)} tensors to {destination}")


if __name__ == "__main__":
    main()
