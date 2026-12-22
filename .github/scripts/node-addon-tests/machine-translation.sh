#!/usr/bin/env bash

set -e

source .github/scripts/common.sh
cd nodejs-addon-examples
download_and_extract https://github.com/k2-fsa/sherpa-onnx/releases/download/mt-models/sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
node ./test_offline_machine_translation.js
rm -rf sherpa-onnx-voxnexus-mt-0.6b-int4
