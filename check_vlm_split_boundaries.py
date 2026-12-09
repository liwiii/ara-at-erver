"""Check the generated FP32 decoder graphs at chunk and V-cache boundaries."""

import argparse
import json
from pathlib import Path

import numpy as np

from qwen3_vl_caffe_splits import causal_mask
from run_vlm_caffe import Cache, Decoder, caffe, scales


def check_prefill(net):
    mask = net.blobs["causal_mask"].data
    scores = net.blobs["QxKt"].data
    rows, context = mask.shape
    # Nonuniform logits make this sensitive to masking and normalization.
    scores[...] = np.cos(np.arange(context, dtype=np.float32) / 13)
    checks = []
    for start, used in (
        (0, rows),
        (rows, rows),
        (2 * rows, 17),
        (context - rows, rows),
    ):
        mask[...] = causal_mask(start, used, rows, context)
        net.forward(start="mask_attention_scores", end="attention_softmax", qdq=0)
        probs = net.blobs["attention_softmax"].data[0]
        for j in sorted({0, used - 1, rows - 1}):
            count = start + min(j + 1, used)
            expected = np.exp(scores[0, :, j, :count].astype(np.float64))
            expected /= expected.sum(axis=-1, keepdims=True)
            np.testing.assert_allclose(
                probs[:, j, :count], expected, rtol=2e-5, atol=2e-8
            )
            assert np.count_nonzero(probs[:, j, count:]) == 0
            checks.append(dict(start=start, used=used, local_row=j, legal_keys=count))
    return checks


def check_decode(model):
    cache = Cache()
    rng = np.random.default_rng(42)
    width = cache.v.shape[1]
    cache.v[:62] = rng.normal(size=(62, width))
    cache.vs[0] = scales(cache.v[:64].T).ravel()
    h = np.asarray(model.embed[[42]])
    rope = np.r_[np.ones(128), np.zeros(128)].astype("f4")
    checks = []
    for pos in (62, 63, 64, 65):
        before, prev_scale = cache.v.copy(), cache.vs.copy()
        diag = {}
        model.layer_forward(0, cache, h, rope, pos, 1, False, None, diag)
        projected = model.layer(0, False).blobs["v_proj_reshape"].data.ravel()
        assert np.isfinite(projected).all() and np.linalg.norm(projected) > 0
        before[pos] = projected
        np.testing.assert_array_equal(cache.v, before)
        g = pos // 64
        prev_scale[g] = scales(before[g * 64 : (g + 1) * 64].T).ravel()
        np.testing.assert_array_equal(cache.vs, prev_scale)
        checks.append(diag)
    return checks


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    caffe.set_mode_cpu()
    model = Decoder()
    result = dict(
        prefill=check_prefill(model.layer(0, True)), decode=check_decode(model)
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Passed FP32 split boundary checks", args.output)
