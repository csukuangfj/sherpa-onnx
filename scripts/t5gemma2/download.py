#!/usr/bin/env python3
# Copyright (c) 2026 Xiaomi Corporation
"""Download the gated Google T5Gemma 2 checkpoint using HF_TOKEN or HF login."""

from huggingface_hub import snapshot_download


def main():
    snapshot_download(
        "google/t5gemma-2-1b-1b",
        local_dir="t5gemma-2-1b-1b",
        allow_patterns=[
            "*.json",
            "*.safetensors",
            "README.md",
            "LICENSE*",
            "NOTICE*",
        ],
    )


if __name__ == "__main__":
    main()
