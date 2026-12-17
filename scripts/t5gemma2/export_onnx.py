#!/usr/bin/env python3
# Copyright (c) 2026 Xiaomi Corporation
"""Export text-only T5Gemma 2 with explicit KV caches; optionally quantize INT4."""

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import onnx
import torch
from torch import nn
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


def register_t5gemma2_text_only() -> None:
    try:
        from transformers.models.t5gemma2 import modeling_t5gemma2 as module
    except Exception:
        return
    encoder = module.T5Gemma2Encoder
    if getattr(encoder, "_translate_textonly_patched", False):
        return
    original_init = encoder.__init__

    class _NoVision:
        @staticmethod
        def from_config(*args, **kwargs):
            return None

    class _NoProjector:
        def __new__(cls, *args, **kwargs):
            return None

    def patched_init(self, *args, **kwargs):
        original_auto_model = module.AutoModel
        original_projector = module.T5Gemma2MultiModalProjector
        module.AutoModel = _NoVision
        # Keep this replacement a type: nested text-model ``post_init`` calls
        # ``isinstance(..., T5Gemma2MultiModalProjector)`` while the encoder is
        # being constructed.
        module.T5Gemma2MultiModalProjector = _NoProjector
        try:
            original_init(self, *args, **kwargs)
        finally:
            module.AutoModel = original_auto_model
            module.T5Gemma2MultiModalProjector = original_projector

    encoder.__init__ = patched_init
    encoder._translate_textonly_patched = True


def rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return x * cos.unsqueeze(1) + torch.cat((-b, a), dim=-1) * sin.unsqueeze(1)


def attend(attn, q, k, v, allowed):
    # Repeat only for attention, keeping the external cache in compact GQA form.
    groups = attn.num_key_value_groups
    k = k.repeat_interleave(groups, dim=1)
    v = v.repeat_interleave(groups, dim=1)
    scores = torch.matmul(q, k.transpose(-1, -2)) * attn.scaling
    scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
    return torch.matmul(scores.softmax(dim=-1), v)


class EncoderForONNX(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.encoder = model.model.encoder.text_model
        self.cross_attn = nn.ModuleList(
            [layer.self_attn for layer in model.model.decoder.layers]
        )

    def forward(self, tokens, attention_mask):
        x = self.encoder.embed_tokens(tokens)
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        distance = positions[:, None] - positions[None, :]
        valid = attention_mask[:, None, None, :].bool()
        for layer in self.encoder.layers:
            local = layer.attention_type == "sliding_attention"
            window = layer.config.sliding_window
            local_mask = ((distance >= 0) & (distance < (window + 1) // 2)) | (
                (distance < 0) & (-distance < window // 2 + 1)
            )
            allowed = valid & local_mask[None, None] if local else valid
            cos, sin = self.encoder.rotary_emb(x, positions[None], layer.attention_type)
            # Explicit masks avoid Transformers' Python/vmap mask construction in tracing.
            mask = torch.zeros_like(allowed, dtype=x.dtype).masked_fill(
                ~allowed, torch.finfo(x.dtype).min
            )
            x = layer(x, position_embeddings=(cos, sin), attention_mask=mask)
        x = self.encoder.norm(x)
        batch, length, _ = x.shape
        keys, values = [], []
        for attn in self.cross_attn:
            k = attn.k_proj(x).view(batch, length, -1, attn.head_dim).transpose(1, 2)
            keys.append(attn.k_norm(k))
            values.append(
                attn.v_proj(x).view(batch, length, -1, attn.head_dim).transpose(1, 2)
            )
        return torch.stack(keys), torch.stack(values)


class DecoderForONNX(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.decoder = model.model.decoder
        self.lm_head = model.lm_head

    def forward(
        self,
        tokens,
        in_n_layer_self_k_cache,
        in_n_layer_self_v_cache,
        n_layer_cross_k,
        n_layer_cross_v,
        attention_mask,
        offset,
    ):
        x = self.decoder.embed_tokens(tokens)
        batch, length, _ = x.shape
        positions = torch.arange(length, device=x.device) + offset[0]
        total = offset[0] + length
        key_positions = torch.arange(total, device=x.device)
        causal = key_positions[None, :] <= positions[:, None]
        cross_allowed = attention_mask[:, None, None, :].bool().expand(-1, 1, length, -1)
        keys, values = [], []
        for i, layer in enumerate(self.decoder.layers):
            attn = layer.self_attn
            h = layer.pre_self_attn_layernorm(x)
            q = attn.q_norm(
                attn.q_proj(h).view(batch, length, -1, attn.head_dim).transpose(1, 2)
            )
            k = attn.k_norm(
                attn.k_proj(h).view(batch, length, -1, attn.head_dim).transpose(1, 2)
            )
            v = attn.v_proj(h).view(batch, length, -1, attn.head_dim).transpose(1, 2)
            cos, sin = self.decoder.rotary_emb(h, positions[None], layer.attention_type)
            q, k = rotate(q, cos, sin), rotate(k, cos, sin)
            out_k = in_n_layer_self_k_cache[i].clone()
            out_v = in_n_layer_self_v_cache[i].clone()
            out_k[:, :, offset[0] : total, :] = k
            out_v[:, :, offset[0] : total, :] = v
            keys.append(out_k)
            values.append(out_v)
            allowed = causal
            if layer.attention_type == "sliding_attention":
                allowed = allowed & (
                    key_positions[None, :]
                    > positions[:, None] - layer.config.sliding_window
                )
            allowed = allowed[None, None].expand(batch, 1, -1, -1)
            allowed = torch.cat((allowed, cross_allowed), dim=-1)
            merged_k = torch.cat((out_k[:, :, :total], n_layer_cross_k[i]), dim=2)
            merged_v = torch.cat((out_v[:, :, :total], n_layer_cross_v[i]), dim=2)
            h = attend(attn, q, merged_k, merged_v, allowed)
            h = attn.o_proj(h.transpose(1, 2).reshape(batch, length, -1))
            x = x + layer.post_self_attn_layernorm(h)
            h = layer.mlp(layer.pre_feedforward_layernorm(x))
            x = x + layer.post_feedforward_layernorm(h)
        logits = self.lm_head(self.decoder.norm(x))
        return logits, torch.stack(keys), torch.stack(values)


def cache_shape(model, batch, capacity):
    c = model.config.decoder
    return (c.num_hidden_layers, batch, c.num_key_value_heads, capacity, c.head_dim)


def export_graph(module, args, path, inputs, outputs, axes, metadata):
    # Trace structure without embedding multi-GB weights in a protobuf. Write
    # the parameters directly to one external data file, avoiding the 2GB limit.
    torch.onnx.export(
        module,
        args,
        str(path),
        export_params=False,
        input_names=inputs,
        output_names=outputs,
        dynamic_axes=axes,
        opset_version=13,
        dynamo=False,
        do_constant_folding=False,
    )
    graph = onnx.load(path, load_external_data=False)
    tensors = dict(module.named_parameters(remove_duplicate=False))
    tensors.update(dict(module.named_buffers(remove_duplicate=False)))
    data_path = path.with_suffix(".onnx.data")
    with data_path.open("wb") as data:
        for value in list(graph.graph.input):
            if value.name in inputs:
                continue
            if value.name not in tensors:
                raise ValueError(f"Unmapped exported parameter: {value.name}")
            array = tensors[value.name].detach().cpu().numpy()
            array = np.ascontiguousarray(array)
            tensor = onnx.TensorProto()
            tensor.name = value.name
            tensor.data_type = onnx.helper.np_dtype_to_tensor_dtype(array.dtype)
            tensor.dims.extend(array.shape)
            tensor.data_location = onnx.TensorProto.EXTERNAL
            for key, val in [
                ("location", data_path.name),
                ("offset", str(data.tell())),
                ("length", str(array.nbytes)),
            ]:
                entry = tensor.external_data.add()
                entry.key, entry.value = key, val
            data.write(memoryview(array).cast("B"))
            graph.graph.initializer.append(tensor)
            graph.graph.input.remove(value)
    onnx.helper.set_model_props(graph, {k: str(v) for k, v in metadata.items()})
    graph.doc_string = (
        "Text-only ONNX conversion with explicit caches by sherpa-onnx contributors."
    )
    onnx.save(graph, path)
    onnx.checker.check_model(str(path))
    print(f"Exported {path} and {data_path}", flush=True)


@torch.inference_mode()
def export(model, output_dir, capacity, source):
    output_dir.mkdir(parents=True, exist_ok=True)
    c = model.config.decoder
    start = model.generation_config.decoder_start_token_id
    if start is None:
        start = (
            c.bos_token_id if c.bos_token_id is not None else model.config.bos_token_id
        )
    if start is None:
        raise ValueError("Cannot determine decoder-start token")
    metadata = {
        "model_type": "t5gemma2",
        "source_model": source,
        "version": 1,
        "num_decoder_layers": c.num_hidden_layers,
        "num_key_value_heads": c.num_key_value_heads,
        "head_dim": c.head_dim,
        "cache_capacity": capacity,
        "vocab_size": c.vocab_size,
        "decoder_start_token_id": start,
        "bos_token_id": model.config.bos_token_id,
        "eos_token_id": model.config.eos_token_id,
        "pad_token_id": model.config.pad_token_id,
        "batch_size": "dynamic",
        "modality": "text-only",
        "license": "Gemma Terms of Use",
    }
    tokens = torch.tensor([[2, 10, 11, 12, 1]])
    mask = torch.ones_like(tokens)
    encoder = EncoderForONNX(model).eval()
    cross = encoder(tokens, mask)
    export_graph(
        encoder,
        (tokens, mask),
        output_dir / "encoder.onnx",
        ["tokens", "attention_mask"],
        ["n_layer_cross_k", "n_layer_cross_v"],
        {
            "tokens": {0: "batch", 1: "source_length"},
            "attention_mask": {0: "batch", 1: "source_length"},
            "n_layer_cross_k": {1: "batch", 3: "source_length"},
            "n_layer_cross_v": {1: "batch", 3: "source_length"},
        },
        metadata,
    )
    decoder = DecoderForONNX(model).eval()
    inputs = [
        "tokens",
        "in_n_layer_self_k_cache",
        "in_n_layer_self_v_cache",
        "n_layer_cross_k",
        "n_layer_cross_v",
        "attention_mask",
        "offset",
    ]
    outputs = ["logits", "out_n_layer_self_k_cache", "out_n_layer_self_v_cache"]
    axes = {
        "tokens": {0: "batch", 1: "n_tokens"},
        "logits": {0: "batch", 1: "n_tokens"},
        "attention_mask": {0: "batch", 1: "source_length"},
    }
    axes.update({n: {1: "batch"} for n in inputs[1:3] + outputs[1:]})
    axes.update({n: {1: "batch", 3: "source_length"} for n in inputs[3:5]})
    shape = cache_shape(model, 1, capacity)
    export_graph(
        decoder,
        (
            tokens[:, :2],
            torch.zeros(shape),
            torch.zeros(shape),
            *cross,
            mask,
            torch.tensor([0]),
        ),
        output_dir / "decoder.onnx",
        inputs,
        outputs,
        axes,
        metadata,
    )


def quantize(output_dir):
    import logging
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    logging.getLogger().setLevel(logging.WARNING)
    for name in ["encoder", "decoder"]:
        path = output_dir / f"{name}.onnx"
        model = onnx.load(path, load_external_data=False)
        # GatherBlockQuantized stores INT4 tensors, which require opset 21.
        # Convert operator schemas rather than only changing the opset number.
        # Keep multi-GB external weights unloaded during protobuf conversion.
        model = onnx.version_converter.convert_version(model, 21)
        onnx.external_data_helper.load_external_data_for_model(model, str(path.parent))
        # Parameters were exported without constant folding. Fold the weight
        # Identity/Transpose nodes so ORT sees constant MatMul RHS tensors.
        weights = {t.name: t for t in model.graph.initializer}
        retained = []
        for node in model.graph.node:
            if node.op_type in ("Identity", "Transpose") and node.input[0] in weights:
                array = onnx.numpy_helper.to_array(weights[node.input[0]])
                if node.op_type == "Transpose":
                    perm = next(
                        (list(a.ints) for a in node.attribute if a.name == "perm"), None
                    )
                    array = np.transpose(array, perm)
                tensor = onnx.numpy_helper.from_array(
                    np.ascontiguousarray(array), node.output[0]
                )
                model.graph.initializer.append(tensor)
                weights[tensor.name] = tensor
            else:
                retained.append(node)
        del model.graph.node[:]
        model.graph.node.extend(retained)
        used = {i for n in retained for i in n.input}
        tensors = [t for t in model.graph.initializer if t.name in used]
        del model.graph.initializer[:]
        model.graph.initializer.extend(tensors)
        del weights, tensors
        q = MatMulNBitsQuantizer(
            model,
            bits=4,
            block_size=32,
            is_symmetric=True,
            op_types_to_quantize=("MatMul", "Gather"),
        )
        q.process()
        props = {p.key: p.value for p in q.model.model.metadata_props}
        props[
            "quantization"
        ] = "INT4 weight-only, block size 32; float32 activations and KV caches"
        onnx.helper.set_model_props(q.model.model, props)
        target = output_dir / f"{name}.int4.onnx"
        q.model.save_model_to_file(str(target), use_external_data_format=False)
        onnx.checker.check_model(str(target))
        print(f"Quantized {target}: {target.stat().st_size / 2**20:.1f} MiB", flush=True)
        del q, model, retained
        gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("t5gemma-2-1b-1b"))
    parser.add_argument("--output-dir", type=Path, default=Path("onnx"))
    parser.add_argument("--cache-capacity", type=int, default=512)
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--quantize-only", action="store_true")
    args = parser.parse_args()
    if args.cache_capacity < 8 or args.num_threads < 1:
        parser.error("Cache capacity must be at least 8 and threads must be positive")
    torch.set_num_threads(args.num_threads)
    if args.quantize_only:
        quantize(args.output_dir)
        return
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
    if model.config.model_type != "t5gemma2":
        raise ValueError("Expected T5Gemma 2")
    export(model, args.output_dir, args.cache_capacity, "google/t5gemma-2-1b-1b")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    tokenizer.save_pretrained(args.output_dir)
    (args.output_dir / "export-config.json").write_text(
        json.dumps(
            {
                "cache_capacity": args.cache_capacity,
                "source_model": "google/t5gemma-2-1b-1b",
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
