#!/usr/bin/env bash
# Copyright (c) 2026 Xiaomi Corporation
set -euo pipefail
cd "$(dirname "$0")"

# Dependencies are installed by CI; use the same pinned versions locally.
if [[ "${SKIP_SELF_TEST:-0}" != 1 ]]; then
  python3 test_onnx.py --self-test
fi
python3 download.py

python3 export_onnx.py
python3 test_onnx.py --verify
# A separate process releases the PyTorch checkpoint before loading ONNX weights.
python3 export_onnx.py --quantize-only
python3 test_onnx.py --check-int4
python3 test_onnx.py --int4

d=sherpa-onnx-t5gemma-2-1b-1b-int4
rm -rf "$d"
mkdir -p "$d"
cp onnx/encoder.int4.onnx "$d/encoder.int4.onnx"
cp onnx/decoder.int4.onnx "$d/decoder.int4.onnx"
cp onnx/tokenizer*.json onnx/export-config.json "$d/"
cp README.md export_onnx.py test_onnx.py "$d/"
# Retain model provenance and copies of both upstream terms and use policy.
cp t5gemma-2-1b-1b/README.md "$d/UPSTREAM_README.md"
for f in t5gemma-2-1b-1b/LICENSE* t5gemma-2-1b-1b/NOTICE*; do
  if [[ -f "$f" ]]; then
    cp "$f" "$d/"
  fi
done
curl --fail --location --retry 3 https://ai.google.dev/gemma/terms -o "$d/GEMMA_TERMS.html"
curl --fail --location --retry 3 https://ai.google.dev/gemma/prohibited_use_policy -o "$d/GEMMA_PROHIBITED_USE_POLICY.html"
# Append the conversion notice, retaining any upstream NOTICE verbatim.
cat >> "$d/NOTICE" <<'EOF'

Gemma is provided under and subject to the Gemma Terms of Use found at gemma.ai/resources/terms.
Source: https://huggingface.co/google/t5gemma-2-1b-1b
Modified by sherpa-onnx contributors: text-only ONNX encoder/decoder conversion
with explicit KV caches. The INT4 variant additionally applies blockwise INT4
weight quantization. The vision encoder is excluded. This conversion is not
endorsed by Google.
Use and redistribution are subject to the included Gemma Terms and Prohibited
Use Policy. These model files are not licensed under sherpa-onnx's Apache-2.0
software license. The upstream checkpoint is pretrained, not a translation-
specialized or instruction-tuned checkpoint.
EOF
python3 generate_manifest.py
# Check the packaged paths before publishing. No original checkpoint is needed.
python3 test_onnx.py --onnx-dir "$d" --int4
COPYFILE_DISABLE=1 tar cjf "$d.tar.bz2" "$d"
ls -lh "$d"/*.onnx "$d.tar.bz2"

# Prepare FP32 files for Hugging Face only; do not create a release tarball.
fp32=sherpa-onnx-t5gemma-2-1b-1b
rm -rf "$fp32"
mkdir -p "$fp32"
for f in "$d"/*; do
  case "$(basename "$f")" in
    *.onnx|provenance.json|SHA256SUMS) continue ;;
  esac
  cp "$f" "$fp32/"
done
# Hard links retain the original export paths without duplicating large weights.
for f in encoder.onnx encoder.onnx.data decoder.onnx decoder.onnx.data; do
  ln "onnx/$f" "$fp32/$f"
done
python3 generate_manifest.py --package-dir "$fp32" --precision fp32
python3 test_onnx.py --onnx-dir "$fp32"
ls -lh "$fp32"/*.onnx "$fp32"/*.data
