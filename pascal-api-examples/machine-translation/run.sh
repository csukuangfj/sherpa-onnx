#!/usr/bin/env bash

set -ex

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
SHERPA_ONNX_DIR=$(cd "$SCRIPT_DIR/../.." && pwd)
MODEL_DIR=sherpa-onnx-voxnexus-mt-0.6b-int4
ARCHIVE=$MODEL_DIR.tar.bz2

if [[ ! -d "$MODEL_DIR" ]]; then
  wget --no-verbose --retry-connrefused --tries=3 \
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/mt-models/$ARCHIVE"
  tar xvf "$ARCHIVE"
fi

fpc \
  -dSHERPA_ONNX_USE_SHARED_LIBS \
  -Fu"$SHERPA_ONNX_DIR/sherpa-onnx/pascal-api" \
  -Fl"$SHERPA_ONNX_DIR/build/install/lib" \
  ./main.pas

export LD_LIBRARY_PATH="$SHERPA_ONNX_DIR/build/install/lib:$LD_LIBRARY_PATH"
export DYLD_LIBRARY_PATH="$SHERPA_ONNX_DIR/build/install/lib:$DYLD_LIBRARY_PATH"

./main
