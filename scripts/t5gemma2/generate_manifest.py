#!/usr/bin/env python3
# Copyright (c) 2026 Xiaomi Corporation
"""Write model provenance and SHA256SUMS for the generated release package."""

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--package-dir", type=Path, default=Path("sherpa-onnx-t5gemma-2-1b-1b-int4")
    )
    parser.add_argument("--precision", choices=("int4", "fp32"), default="int4")
    args = parser.parse_args()
    folder = args.package_dir
    source = Path("t5gemma-2-1b-1b")
    manifest = {
        "source": "google/t5gemma-2-1b-1b",
        "files": {path.name: sha256(path) for path in sorted(source.glob("*.json"))},
        "quantization": (
            "symmetric INT4 weights, block size 32; float32 activations and KV caches"
            if args.precision == "int4"
            else "none; float32 weights, activations and KV caches"
        ),
    }
    (folder / "provenance.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    with (folder / "SHA256SUMS").open("w", encoding="utf-8") as output:
        for path in sorted(folder.iterdir()):
            if path.is_file() and path.name != "SHA256SUMS":
                output.write(f"{sha256(path)}  {path.name}\n")


if __name__ == "__main__":
    main()
