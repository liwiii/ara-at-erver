"""Prepare the shared text/RoPE inputs and run the ONNX decoder on ONNX vision outputs."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq
import torch
from PIL import Image
from transformers import AutoConfig, AutoProcessor
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLModel,
    Qwen3VLTextRotaryEmbedding,
)

from vision_eval_common import DATA, MODEL, HEADS, digest, save_arrays

DECODE_STEPS = 10


def prepare(run):
    proc = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    cfg = AutoConfig.from_pretrained(MODEL, local_files_only=True)
    rotary = Qwen3VLTextRotaryEmbedding(cfg.text_config)
    images = json.loads((run / "inputs.json").read_text())["samples"]
    dataset = pq.ParquetFile(DATA / "data/test-00000-of-00001.parquet")
    rows = next(
        dataset.iter_batches(batch_size=len(images), columns=["id", "question"])
    ).to_pylist()
    dest = run / "language_inputs"
    dest.mkdir(exist_ok=True)
    manifest = []
    for row, meta in zip(rows, images, strict=True):
        name = row["id"]
        assert name == meta["id"]
        msg = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": row["question"]},
                ],
            }
        ]
        prompt = proc.apply_chat_template(
            msg, tokenize=False, add_generation_prompt=True
        )
        with Image.open(run / "images" / f"{name}.png") as image:
            x = proc(text=[prompt], images=[image], return_tensors="pt")
        assert digest(x.pixel_values.numpy().tobytes()) == meta["pixel_sha256"]
        ids = x.input_ids[0].numpy()
        image_rows = np.flatnonzero(ids == cfg.image_token_id)
        pos, delta = Qwen3VLModel.get_rope_index(
            SimpleNamespace(config=cfg),
            x.input_ids,
            image_grid_thw=x.image_grid_thw,
            attention_mask=x.attention_mask,
        )
        future = (
            (torch.arange(len(ids), len(ids) + DECODE_STEPS) + int(delta.item()))
            .view(1, 1, -1)
            .expand(3, 1, -1)
        )
        cos, sin = rotary(
            torch.empty((), dtype=torch.bfloat16), torch.cat((pos, future), dim=-1)
        )
        rope = torch.cat((cos, sin), dim=-1)[0].float().numpy()
        np.savez(dest / f"{name}.npz", ids=ids, image_rows=image_rows, rope=rope)
        manifest.append(
            dict(
                id=name,
                question=row["question"],
                prompt=prompt,
                prompt_tokens=len(ids),
                input_ids_sha256=digest(ids.tobytes()),
                pixels_sha256=meta["pixel_sha256"],
            )
        )
    (run / "prompts.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)
    )
    return manifest, cfg.text_config


def infer_sample(net, past_names, cfg, inputs, vision):
    ids, rope = inputs["ids"], inputs["rope"]
    image_rows = inputs["image_rows"][:, None]
    outputs = ["logits"] + [name.replace("past_", "present_", 1) for name in past_names]

    def forward(tokens, positions, rows, features, mask, cache):
        cos, sin = np.split(positions[:, None, :], 2, axis=-1)
        feed = dict(zip(past_names, cache, strict=True))
        feed.update(
            features,
            input_ids=tokens,
            image_rows=rows,
            rope_cos=cos,
            rope_sin=sin,
            causal_bias=mask,
        )
        logits, *present = net.run(outputs, feed)
        return logits[0], present

    # Prefill the whole prompt with the visual embeddings and an empty KV cache.
    length = len(ids)
    empty = np.empty((cfg.num_key_value_heads, 0, cfg.head_dim), np.float32)
    mask = np.triu(np.full((length, length), -1e30, np.float32), k=1)
    first, cache = forward(
        ids, rope[:length], image_rows, vision, mask, [empty] * len(past_names)
    )

    # Decode one greedy token at a time using the cache returned by the previous call.
    scores = [first]
    empty_vision = {name: value[:0] for name, value in vision.items()}
    for pos in range(length, length + DECODE_STEPS):
        token = np.array([scores[-1].argmax()], dtype=np.int64)
        mask = np.zeros((1, pos + 1), np.float32)
        logits, cache = forward(
            token, rope[pos : pos + 1], image_rows[:0], empty_vision, mask, cache
        )
        scores.append(logits)
    return np.stack(scores), cache


@torch.inference_mode()
def main(run, threads):
    torch.set_num_threads(2)
    manifest, cfg = prepare(run)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    net = ort.InferenceSession(
        str(DATA / "onnx_compare/llm/llm.onnx"),
        opts,
        providers=["CPUExecutionProvider"],
    )
    past_names = [
        f"past_{k}_{i}" for i in range(cfg.num_hidden_layers) for k in ("k", "v")
    ]
    dest, kv_dir = run / "onnx_language", run / "onnx_kv"
    dest.mkdir(exist_ok=True)
    kv_dir.mkdir(exist_ok=True)
    for row in manifest:
        name = row["id"] + ".npz"
        with (
            np.load(run / "language_inputs" / name) as inputs,
            np.load(run / "onnx" / name) as v,
        ):
            logits, cache = infer_sample(
                net, past_names, cfg, inputs, {k: v[k] for k in HEADS}
            )
        ids = logits.argmax(axis=1)
        save_arrays(dest / name, logits=logits, next_ids=ids)
        save_arrays(
            kv_dir / name, keys=np.stack(cache[0::2]), values=np.stack(cache[1::2])
        )
        print(row["id"], "generated", ids[:DECODE_STEPS].tolist(), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("--threads", type=int, default=16)
    args = cli.parse_args()
    main(args.run.resolve(), args.threads)
