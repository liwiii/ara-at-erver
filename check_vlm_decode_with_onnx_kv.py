"""Measure a native Caffe decode step from the same ONNX token and KV history at every position."""

import argparse
import json
from pathlib import Path

import numpy as np

from run_vlm_caffe import Cache, Decoder, caffe, scales
from compare_vlm_prefill_decode import score, aggregate


def import_prefix(cache, keys, values, length):
    # ONNX [heads, tokens, head_dim] -> SDK external cache [tokens, heads * head_dim].
    groups = length // 64 + 1
    stop = groups * 64
    cache.k[:length] = keys[:, :length].transpose(1, 0, 2).reshape(length, -1)
    cache.ks[:length] = scales(cache.k[:length])
    cache.v[:length] = values[:, :length].transpose(1, 0, 2).reshape(length, -1)
    cache.k[length:stop] = 0
    cache.ks[length:stop] = 0
    cache.v[length:stop] = 0
    grouped = cache.v[:stop].reshape(groups, 64, 1024).transpose(0, 2, 1)
    cache.vs[:groups] = scales(grouped)[:, :, 0]


def main(run, check_v_write=False):
    caffe.set_mode_cpu()
    net = Decoder(host_control=check_v_write)
    dst = run / (
        "caffe_decode_v_write_control" if check_v_write else "caffe_decode_onnx_kv"
    )
    dst.mkdir(exist_ok=True)
    rows = json.loads((run / "prompts.json").read_text())
    if check_v_write:
        rows = rows[:1]
    accum, samples, per_step = [], [], [[] for _ in range(10)]
    for row in rows:
        name = row["id"]
        with (
            np.load(run / "onnx_language" / f"{name}.npz") as o,
            np.load(run / "language_inputs" / f"{name}.npz") as x,
        ):
            reference, ids, rope = o["logits"], o["next_ids"], x["rope"]
        with np.load(run / "onnx_kv" / f"{name}.npz") as z:
            keys, values = z["keys"], z["values"]
        length = row["prompt_tokens"]
        assert keys.shape == values.shape == (36, 8, length + 10, 128)
        cache = Cache()
        detail, scores = [], []
        for k in range(10):
            start = length + k
            h = net.embed[[ids[k]]]
            diag = {}
            for i in range(36):
                import_prefix(cache, keys[i], values[i], start)
                h = net.layer_forward(
                    i,
                    cache,
                    h,
                    rope[start],
                    start,
                    1,
                    False,
                    None,
                    diag if i == 0 else None,
                )
            actual = net.logits(h[0])
            scores.append(actual)
            pair = score(reference[k + 1], actual)
            accum.append(pair)
            per_step[k].append(pair)
            detail.append(
                dict(
                    step=k + 1,
                    input_token=int(ids[k]),
                    **pair[1],
                    layer0_cache_check=diag,
                )
            )
        np.save(dst / f"{name}.npy", np.stack(scores))
        samples.append(dict(id=name, steps=detail))
        print(name, "top1", sum(d["top1_equal"] for d in detail), "/ 10", flush=True)
    report = dict(
        mode="Caffe decode with ONNX token and all 36 layers' ONNX past K/V restored before every step",
        current_v_write="host FP32 projected V append"
        if check_v_write
        else "generated FP32 decode split V projection written at the absolute cache position",
        sample_count=len(rows),
        summary=aggregate(accum),
        by_decode_step=[
            dict(step=i + 1, **aggregate(col)) for i, col in enumerate(per_step)
        ],
        samples=samples,
    )
    target = run / (
        "decode_v_write_control.json"
        if check_v_write
        else "decode_onnx_kv_comparison.json"
    )
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temp.replace(target)
    print(json.dumps(report["summary"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument(
        "--check-v-write",
        action="store_true",
        help="Check only the projected V append on the first sample",
    )
    args = p.parse_args()
    main(args.run.resolve(), args.check_v_write)
