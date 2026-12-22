#!/usr/bin/env bash

set -ex

source ./swift-api-examples/setup.sh
cd swift-api-examples

curl -fSL --retry 3 -O \
  https://github.com/k2-fsa/sherpa-onnx/releases/download/mt-models/sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
tar xvf sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2

swiftc \
  "${sherpa_onnx_link_flags[@]}" \
  -I "$sherpa_onnx_install_dir/include" \
  -import-objc-header ./SherpaOnnx-Bridging-Header.h \
  ./offline-machine-translation.swift ./SherpaOnnx.swift \
  -L "$sherpa_onnx_install_dir/lib" \
  -l sherpa-onnx-c-api \
  -l onnxruntime \
  -o ./offline-machine-translation

./offline-machine-translation
