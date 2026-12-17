#!/usr/bin/env python3
# Copyright (c) 2026 Xiaomi Corporation
"""Test text-only T5Gemma 2 ONNX graphs, with reference checks and KV caches."""

import argparse
import json
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from transformers.modeling_outputs import BaseModelOutput

from export_onnx import (
    EncoderForONNX,
    DecoderForONNX,
    cache_shape,
    export,
    quantize,
    register_t5gemma2_text_only,
)


@torch.inference_mode()
def verify(model, encoder, decoder, output_dir, capacity):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = torch.get_num_threads()
    enc_session = ort.InferenceSession(
        str(output_dir / "encoder.onnx"), options, providers=["CPUExecutionProvider"]
    )
    dec_session = ort.InferenceSession(
        str(output_dir / "decoder.onnx"), options, providers=["CPUExecutionProvider"]
    )
    # Different lengths from the export trace, padding, cached steps,
    # multi-token decoding, and the local attention boundary.
    for batch, source_length, chunks in [
        (1, 11, [3, 1, 2]),
        (2, 17, [1, 2]),
        (1, 515, [1]),
    ]:
        tokens = torch.randint(
            10, min(1000, model.config.decoder.vocab_size), (batch, source_length)
        )
        mask = torch.ones_like(tokens)
        mask[:, -2:] = 0
        if batch > 1:
            mask[1, -5:] = 0
        ref_hidden = model.model.encoder(
            input_ids=tokens, attention_mask=mask
        ).last_hidden_state
        expected_cross = []
        for field in ("k", "v"):
            tensors = []
            for layer in model.model.decoder.layers:
                a = layer.self_attn
                t = (
                    getattr(a, f"{field}_proj")(ref_hidden)
                    .view(batch, source_length, -1, a.head_dim)
                    .transpose(1, 2)
                )
                tensors.append(a.k_norm(t) if field == "k" else t)
            expected_cross.append(torch.stack(tensors))
        cross = encoder(tokens, mask)
        ort_cross = enc_session.run(
            None, {"tokens": tokens.numpy(), "attention_mask": mask.numpy()}
        )
        for expected, actual, exported in zip(expected_cross, cross, ort_cross):
            torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-4)
            np.testing.assert_allclose(exported, expected.numpy(), atol=3e-4, rtol=3e-4)
        shape = cache_shape(model, batch, capacity)
        k, v = torch.zeros(shape), torch.zeros(shape)
        ort_k, ort_v = k.numpy(), v.numpy()
        prefix = torch.empty(batch, 0, dtype=torch.long)
        offset = 0
        for count in chunks:
            step_tokens = torch.randint(
                10, min(1000, model.config.decoder.vocab_size), (batch, count)
            )
            prefix = torch.cat((prefix, step_tokens), dim=1)
            reference = model(
                encoder_outputs=BaseModelOutput(last_hidden_state=ref_hidden),
                attention_mask=mask,
                decoder_input_ids=prefix,
                use_cache=False,
            ).logits[:, -count:]
            step = torch.tensor([offset], dtype=torch.long)
            logits, k, v = decoder(step_tokens, k, v, *cross, mask, step)
            feeds = dict(
                zip(
                    [x.name for x in dec_session.get_inputs()],
                    [
                        step_tokens.numpy(),
                        ort_k,
                        ort_v,
                        *ort_cross,
                        mask.numpy(),
                        step.numpy(),
                    ],
                )
            )
            ort_logits, ort_k, ort_v = dec_session.run(None, feeds)
            torch.testing.assert_close(logits, reference, atol=5e-4, rtol=5e-4)
            np.testing.assert_allclose(
                ort_logits, reference.numpy(), atol=8e-4, rtol=8e-4
            )
            np.testing.assert_allclose(ort_k, k.numpy(), atol=3e-4, rtol=3e-4)
            np.testing.assert_allclose(ort_v, v.numpy(), atol=3e-4, rtol=3e-4)
            offset += count
        print(
            f"Verified batch={batch}, source={source_length}, decoder chunks={chunks}",
            flush=True,
        )


def sessions(directory, int4):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    suffix = ".int4.onnx" if int4 else ".onnx"
    return tuple(
        ort.InferenceSession(
            str(directory / (name + suffix)), opts, providers=["CPUExecutionProvider"]
        )
        for name in ["encoder", "decoder"]
    )


def generate(directory, int4, prompt, limit):
    start = perf_counter()
    encoder, decoder = sessions(directory, int4)
    print(f"Model load time: {perf_counter() - start:.3f} s")
    meta = decoder.get_modelmeta().custom_metadata_map
    capacity = int(meta["cache_capacity"])
    if not 1 <= limit <= capacity:
        raise ValueError(f"max-new-tokens must be between 1 and {capacity}")
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    # Follow this checkpoint's tokenizer postprocessor. No VoxNexus tags/EOS.
    tokens = tokenizer(prompt, return_tensors="np")["input_ids"].astype(np.int64)
    mask = np.ones_like(tokens)
    shape = (
        int(meta["num_decoder_layers"]),
        1,
        int(meta["num_key_value_heads"]),
        capacity,
        int(meta["head_dim"]),
    )
    k, v = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    token = np.array([[int(meta["decoder_start_token_id"])]], np.int64)
    generated = []
    start = perf_counter()
    ck, cv = encoder.run(None, {"tokens": tokens, "attention_mask": mask})
    for offset in range(limit):
        logits, k, v = decoder.run(
            None,
            {
                "tokens": token,
                "in_n_layer_self_k_cache": k,
                "in_n_layer_self_v_cache": v,
                "n_layer_cross_k": ck,
                "n_layer_cross_v": cv,
                "attention_mask": mask,
                "offset": np.array([offset], np.int64),
            },
        )
        if not all(np.isfinite(t).all() for t in (logits, k, v)):
            raise ValueError("Nonfinite decoder output")
        next_id = int(logits[0, -1].argmax())
        generated.append(next_id)
        if next_id == int(meta["eos_token_id"]):
            break
        token = np.array([[next_id]], np.int64)
    elapsed = perf_counter() - start
    print(f"Input: {prompt}")
    print(f"Output: {tokenizer.decode(generated, skip_special_tokens=True)}")
    print(
        f"{tokens.shape[1]} encoder tokens; {len(generated)} generated tokens "
        f"in {elapsed:.3f} s ({len(generated)/elapsed:.2f} tokens/s)"
    )
    if generated[-1] != int(meta["eos_token_id"]):
        print("Token limit reached without EOS; output may be incomplete.")


def check_int4(directory, model):
    # Quantization changes logits: check finite outputs and cache consistency,
    # not numerical equivalence with float32. Use nonzero offsets and batch 2.
    encoder, decoder = sessions(directory, True)
    for batch, length in [(1, 11), (2, 17), (1, 515)]:
        ids = np.full((batch, length), 10, np.int64)
        mask = np.ones_like(ids)
        mask[:, -2:] = 0
        if batch == 2:
            mask[1, -4:] = 0
        ck, cv = encoder.run(None, {"tokens": ids, "attention_mask": mask})
        shape = cache_shape(model, batch, 16)
        # Read the fixed capacity from the graph metadata, not the test shape.
        shape = (
            *shape[:3],
            int(decoder.get_modelmeta().custom_metadata_map["cache_capacity"]),
            shape[-1],
        )
        k, v = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
        for offset, count in [(0, 3), (3, 1), (4, 2)]:
            logits, k, v = decoder.run(
                None,
                {
                    "tokens": np.full((batch, count), 2, np.int64),
                    "in_n_layer_self_k_cache": k,
                    "in_n_layer_self_v_cache": v,
                    "n_layer_cross_k": ck,
                    "n_layer_cross_v": cv,
                    "attention_mask": mask,
                    "offset": np.array([offset], np.int64),
                },
            )
            assert logits.shape == (batch, count, model.config.decoder.vocab_size)
            assert all(np.isfinite(t).all() for t in (logits, k, v))
            assert not k[:, :, :, offset + count :, :].any()
            assert not v[:, :, :, offset + count :, :].any()
        print(f"INT4 smoke check passed: batch={batch}, source={length}")


def self_test():
    from transformers import T5Gemma2Config, T5Gemma2ForConditionalGeneration
    from transformers.models.t5gemma2.configuration_t5gemma2 import (
        T5Gemma2TextConfig,
        T5Gemma2DecoderConfig,
        T5Gemma2EncoderConfig,
    )

    torch.manual_seed(0)
    register_t5gemma2_text_only()
    common = dict(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        vocab_size=64,
        sliding_window=8,
        layer_types=["sliding_attention", "full_attention"],
        query_pre_attn_scalar=16,
        max_position_embeddings=1024,
        rope_parameters={
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000},
            "full_attention": {
                "rope_type": "linear",
                "factor": 8.0,
                "rope_theta": 1000000,
            },
        },
    )
    config = T5Gemma2Config(
        encoder=T5Gemma2EncoderConfig(text_config=T5Gemma2TextConfig(**common)),
        decoder=T5Gemma2DecoderConfig(**common),
        vocab_size=64,
        bos_token_id=2,
        eos_token_id=1,
        pad_token_id=0,
    )
    config._attn_implementation = "eager"
    model = T5Gemma2ForConditionalGeneration(config).float().eval()
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        export(model, directory, 16, "synthetic-t5gemma2-test")
        verify(model, EncoderForONNX(model), DecoderForONNX(model), directory, 16)
        quantize(directory)
        check_int4(directory, model)
    print(
        "Self-test passed: synthetic random model, not checkpoint quality validation."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx-dir", type=Path, default=Path("onnx"))
    parser.add_argument("--model-dir", type=Path, default=Path("t5gemma-2-1b-1b"))
    parser.add_argument("--int4", action="store_true")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Compare float32 ONNX/wrappers to checkpoint",
    )
    parser.add_argument("--check-int4", action="store_true")
    parser.add_argument(
        "--self-test", action="store_true", help="Tiny random model; no downloads"
    )
    parser.add_argument(
        "--text",
        default="Translate English to Chinese: The meeting starts at nine tomorrow morning.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.self_test:
        self_test()
        return
    if args.verify or args.check_int4:
        register_t5gemma2_text_only()
        model = (
            AutoModelForSeq2SeqLM.from_pretrained(
                args.model_dir,
                dtype=torch.float32,
                attn_implementation="eager",
                local_files_only=True,
            )
            .float()
            .eval()
        )
        capacity = int(
            json.loads((args.onnx_dir / "export-config.json").read_text())[
                "cache_capacity"
            ]
        )
        if args.verify:
            verify(
                model,
                EncoderForONNX(model),
                DecoderForONNX(model),
                args.onnx_dir,
                capacity,
            )
        if args.check_int4:
            check_int4(args.onnx_dir, model)
        return
    generate(args.onnx_dir, args.int4, args.text, args.max_new_tokens)


if __name__ == "__main__":
    main()
