#!/usr/bin/env bash

set -ex

dart pub get

MODEL_DIR=sherpa-onnx-voxnexus-mt-0.6b-int4
if [ ! -f "$MODEL_DIR/encoder.onnx" ]; then
  wget --no-verbose --retry-connrefused --tries=3 \
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/mt-models/$MODEL_DIR.tar.bz2"
  tar xvf "$MODEL_DIR.tar.bz2"
  rm "$MODEL_DIR.tar.bz2"
fi

dart run ./bin/main.dart
