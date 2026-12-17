---
license: gemma
base_model: google/t5gemma-2-1b-1b
library_name: onnxruntime
pipeline_tag: text2text-generation
tags:
  - sherpa-onnx
  - onnx
  - t5gemma2
  - text2text-generation
  - int4
---

# T5Gemma 2 1B–1B text-only ONNX export

Source: https://huggingface.co/google/t5gemma-2-1b-1b

This directory exports the text encoder and decoder with explicit KV caches,
then produces FP32 files and a symmetric INT4 weight-only package. Batch size, encoder sequence
length, and decoder input length are dynamic. Activations and KV caches are
float32. The fixed self-cache capacity defaults to 512 positions. Encoder and
decoder layer counts, vocabulary size, token IDs, and cache dimensions are read
from model configuration and written into ONNX metadata.

The upstream checkpoint is **pretrained**, not a translation-specialized or
instruction-tuned model. The example translation prompt is a generation smoke
test, not evidence of translation quality. VoxNexus language tags are not added.
The vision tower and projector are skipped; image inputs are not supported.
These graphs require a T5Gemma 2 runtime adapter and cannot be passed to the
existing sherpa-onnx Whisper or Cohere recognizers unchanged.

## Run the export

Use Python 3.12 and the versions pinned in CI:

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==5.13.0 tokenizers==0.22.2 onnx==1.22.0 onnxruntime==1.27.0 onnx_ir==0.2.1 huggingface_hub safetensors numpy
# Authenticate using an account with access to the gated Google checkpoint.
# Set HF_TOKEN securely in your environment, or use `hf auth login`.
bash run.sh
```

`run.sh` calls `download.py` to download the checkpoint, exports float32 graphs, compares them with
Transformers, quantizes the constant matrix and embedding weights to INT4, checks
the INT4 graphs, runs prompt generation, calls `generate_manifest.py` to write
provenance and SHA256 checksums, and packages:

```text
sherpa-onnx-t5gemma-2-1b-1b-int4.tar.bz2
└── sherpa-onnx-t5gemma-2-1b-1b-int4/
    ├── encoder.int4.onnx
    ├── decoder.int4.onnx
    ├── tokenizer.json
    ├── tokenizer_config.json
    ├── export-config.json
    ├── README.md
    ├── UPSTREAM_README.md
    ├── GEMMA_TERMS.html
    ├── GEMMA_PROHIBITED_USE_POLICY.html
    ├── NOTICE
    ├── provenance.json
    ├── SHA256SUMS
    ├── export_onnx.py
    └── test_onnx.py
```

Any license files provided by the upstream snapshot are also retained. The
upstream model is subject to the Gemma Terms and Prohibited Use Policy, which
remain applicable to the converted weights. These weights are not Apache-2.0.
`NOTICE` identifies the conversion and does not imply endorsement by Google.
Any upstream `NOTICE` is preserved before adding the conversion notice.

The FP32 directory `sherpa-onnx-t5gemma-2-1b-1b` contains `encoder.onnx`,
`encoder.onnx.data`, `decoder.onnx`, and `decoder.onnx.data`, together with the
same tokenizer, model configuration, example scripts, and license documents.
Its provenance and checksums describe the FP32 files. Keep each graph together
with its external weight file. FP32 files are published only to Hugging Face;
only the INT4 package is included in the GitHub release.

Hugging Face repositories:

- FP32: https://huggingface.co/csukuangfj/sherpa-onnx-t5gemma-2-1b-1b
- INT4: https://huggingface.co/csukuangfj/sherpa-onnx-t5gemma-2-1b-1b-int4

The upstream model card declares `license: gemma` and requires accepting Google's
access terms on Hugging Face. Visit the source model page while logged in and
accept those terms using the account that owns the download token. A token alone
does not grant gated-model access. The converted model card retains
`license: gemma` and uses `pipeline_tag: text2text-generation` because the export
supports text inputs only. Upstream `extra_gated_*` fields describe its access
page; copying those fields does not configure access gating for a new repository.

FP32 graphs use opset 13 and the legacy PyTorch exporter with `dynamo=False`.
Float32 graphs can exceed protobuf's 2 GiB limit. The exporter traces the graph
without parameters, then streams named parameters into one external data file
per graph. Keep each float32 `.onnx` together with its `.onnx.data` file. INT4
weights are folded and quantized in a separate process; the packaged INT4 graphs
are self-contained. Before quantization, the graph is converted to opset 21
with ONNX's version converter while the external weights remain unloaded.
This preserves operator semantics across opset versions. INT4 graphs use
ONNX Runtime's `MatMulNBits` and
`GatherBlockQuantized` operators at opset 21. Deployment builds need both kernels.

Expect substantial disk/RAM use: the original multimodal checkpoint is about
4.2 GB, the temporary float32 text graphs contain several more GB of weights,
and quantization/reference checks add transient copies. CI frees disk space and
adds swap. INT4 encoder plus decoder storage is estimated at 1.35–1.4 GiB; the
actual export logs report measured sizes. No full-checkpoint export has been
measured locally.

## Individual commands

```bash
python export_onnx.py --model-dir t5gemma-2-1b-1b --output-dir onnx
python test_onnx.py --model-dir t5gemma-2-1b-1b --onnx-dir onnx --verify
python export_onnx.py --output-dir onnx --quantize-only
python test_onnx.py --model-dir t5gemma-2-1b-1b --onnx-dir onnx --check-int4
python test_onnx.py --onnx-dir onnx --int4 \
  --text 'Translate English to Chinese: The meeting starts at nine tomorrow morning.'
```

To use an extracted release package:

```bash
python sherpa-onnx-t5gemma-2-1b-1b-int4/test_onnx.py \
  --onnx-dir sherpa-onnx-t5gemma-2-1b-1b-int4 --int4 --max-new-tokens 64
```

The included Python example needs the dependencies above; it does not need the
original checkpoint for generation. It prints model-load time, generated text,
token counts, translation/generation time, and throughput. Source text follows
this checkpoint's tokenizer postprocessor (BOS insertion); no extra EOS or
translation-language tags are appended.

For the FP32 files, omit `--int4`:

```bash
python sherpa-onnx-t5gemma-2-1b-1b/test_onnx.py \
  --onnx-dir sherpa-onnx-t5gemma-2-1b-1b --max-new-tokens 64
```

## Graph contract

`B` is batch, `S` source length, `T` decoder input length, `L` decoder layers,
`H` KV heads, `D` head dimension, and `C` fixed cache capacity. For 1B–1B,
`L=26`, `H=1`, `D=256`, and vocabulary size is 262144.

| Graph | Tensor | Shape and type |
| --- | --- | --- |
| Encoder input | `tokens` | `[B,S]` int64 |
| Encoder input | `attention_mask` | `[B,S]` int64, 1=valid, 0=padding |
| Encoder output | `n_layer_cross_k`, `n_layer_cross_v` | `[L,B,H,S,D]` float32 |
| Decoder input | `tokens` | `[B,T]` int64 |
| Decoder input | `in_n_layer_self_k_cache`, `in_n_layer_self_v_cache` | `[L,B,H,C,D]` float32 |
| Decoder input | `n_layer_cross_k`, `n_layer_cross_v` | `[L,B,H,S,D]` float32 |
| Decoder input | `attention_mask` | `[B,S]` int64 |
| Decoder input | `offset` | `[1]` int64 |
| Decoder output | `logits` | `[B,T,vocab_size]` float32 |
| Decoder output | `out_n_layer_self_k_cache`, `out_n_layer_self_v_cache` | `[L,B,H,C,D]` float32 |

Initialize self caches to zero. Run the encoder once. Start the decoder with
its start token (resolved from generation configuration, falling back to decoder
BOS/top-level BOS), and offset zero. Select the last position's highest-scoring
token, feed the returned caches back, and increment offset by `T`. Stop at EOS
or the output limit. Require `offset+T <= C`. Batched sequences share an offset;
source padding is masked. The example generation loop uses batch one.

Encoder attention preserves full and bidirectional local layers. Decoder
attention preserves RoPE, grouped query attention, and joint target/source
attention, with target causal/local masks and full source access. The encoder
precomputes normalized source keys and values for every decoder layer.
