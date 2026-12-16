"""Compare 108_feeds.npz -> vision.dvm against the Caffe FP32 reference.

Run with the board's liwiii Python. --inputs-only requires only NumPy.
"""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
SDK = ROOT.parent / 'ara-rt-r3.0-linux-aarch64/aarch64/include'
MODEL = ROOT.parent / 'ara_dvm/vision/vision.dvm'
VISION = 'vision_input'
RESIDUAL = 'vision_post_patch_embed_residual_input'
ROPE = 'rope_table'
OUTPUTS = {'deepstack_0': 'deepstack_merger_5', 'deepstack_1': 'deepstack_merger_11',
           'deepstack_2': 'deepstack_merger_17', 'image_embeds': 'merger'}


def quantize(x):
    """my_demo.py group quantization with a defined zero-group exponent."""
    blocks = x.astype(np.float32).reshape(-1, 64)
    peak = np.abs(blocks).max(axis=1)
    exponent = np.where(peak == 0, 0, 6 - np.floor(np.log2(np.where(peak == 0, 1, peak))))
    if np.any((exponent < -128) | (exponent > 127)):
        raise ValueError('Scale does not fit in int8')
    s = exponent.astype(np.int8)
    scaled = np.ldexp(blocks.astype(np.float64), s[:, None])
    q = np.clip(np.floor(scaled + 0.5), -128, 127).astype(np.int8)
    return q.reshape(x.shape), s.reshape(*x.shape[:-1], x.shape[-1] // 64)


def dequantize(q, s):
    if q.shape != (*s.shape[:-1], s.shape[-1] * 64):
        raise ValueError(f'Unexpected data/scale shapes {q.shape}, {s.shape}')
    return np.ldexp(q.astype(np.float32).reshape(-1, 64),
                    -s.astype(np.int32).reshape(-1, 1)).reshape(q.shape)


def metrics(key, actual, reference):
    if actual.shape != reference.shape:
        raise ValueError(f'{key} shape mismatch {actual.shape} vs {reference.shape}')
    a, b = actual.ravel().astype('f8'), reference.ravel().astype('f8')
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError(f'{key} contains nonfinite values')
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    diff = np.abs(a - b)
    row = dict(name=key, n=a.size, cosine=a @ b / norm if norm else np.nan,
               mae=diff.mean(), rmse=np.sqrt(np.mean(diff ** 2)), max_abs=diff.max(),
               different=np.count_nonzero(diff))
    print('{name:46} cos={cosine:.9f}  MAE={mae:.8f}  RMSE={rmse:.8f}  '
          'max={max_abs:.8f}  diff={different}/{n}'.format(**row))
    return row


def save_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare(feeds, mode, dest):
    # Fixed qn=128 for RoPE. Preserve my_demo.py's truncation by default.
    y = feeds[ROPE] * 128
    if mode == 'round':
        y = np.floor(y + 0.5)
    quant = {ROPE: np.clip(y, -128, 127).astype('i1')}
    restored = {ROPE: quant[ROPE].astype('f4') / 128}
    for name in (VISION, RESIDUAL):
        skey = name + '_scale'
        q, s = quantize(feeds[name])
        quant[name], quant[skey] = q, s
        restored[name], restored[skey] = dequantize(q, s), s.astype('f4')
    print('Input round trip vs FP32 feeds, RoPE:', mode)
    rows = [metrics(k, restored[k], feeds[k]) for k in quant]
    save_csv(dest / 'inputs.csv', rows)
    np.savez(dest / 'inputs_int8.npz', **quant)
    np.savez(dest / 'inputs_restored.npz', **restored)
    return quant


def checked(result, op):
    status, obj = result
    if status.value != 0:
        raise RuntimeError(f'{op} failed: {status}')
    return obj


def infer(quant, endpoint):
    sys.path.insert(0, str(SDK))
    from dvapi import DVSession, DVTensor
    connection = checked(DVSession.create_via_unix_socket('/var/run/proxy.sock'), 'connect')
    with connection as conn:
        eps = checked(conn.get_endpoint_list(), 'get_endpoint_list')
        ep = eps[endpoint]
        print('DVM:', MODEL, 'endpoint:', ep)
        model = checked(conn.load_model_from_file(ep, str(MODEL)), 'load_model')
        ip, op = model.input_param, model.output_param
        buffers, tensors = [], []
        if len(ip) != len(quant) or len(op) != 2 * len(OUTPUTS):
            raise ValueError('Unexpected vision model I/O count')
        for i in range(len(ip)):
            p = ip[i]
            x = np.ascontiguousarray(quant[p.blob_name]).ravel()
            if x.nbytes != p.size:
                raise ValueError(f'Wrong input size for {p.blob_name}')
            buffers.append(x)
            tensors.append(DVTensor(x, p))
        response = checked(model.infer_sync(tensors, timeout=50000, endpoint=ep), 'infer_sync')
        raw = {}
        for i in range(len(op)):
            p = op[i]
            data = np.asarray(response.outputs[i].numpy_data)
            print('output', i, p.blob_name, p.blob_id, p.height, p.width, data.dtype)
            if data.dtype != np.int8 or data.size != p.height * p.width:
                raise ValueError(f'Unexpected output buffer for {p.blob_name}')
            raw[p.blob_name] = data.reshape(p.height, p.width).copy()
        # DVAPI destructors must release the request and model before session.close().
        del response, model
        return raw


def compare(raw, refs, dest):
    pred, errors, tokens = {}, {}, {}
    rows = []
    print('DVM group64 FP32 vs Caffe FP32')
    for key, layer in OUTPUTS.items():
        prefix = f'qwen3_vl_{layer}_mlp_fc2'
        q = raw[prefix + '_reshape_permute']
        s = raw[prefix + '_scale_reshape_permute']
        pred[key] = dequantize(q, s)
        rows.append(metrics(key, pred[key], refs[key]))
        errors[key] = pred[key] - refs[key]
        a, b = pred[key].astype('f8'), refs[key].astype('f8')
        norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        cos = np.divide((a*b).sum(axis=1), norms,
                        out=np.full(len(a), np.nan), where=norms != 0)
        tokens[key] = cos
        rows[-1].update(token_cos_min=np.nanmin(cos), token_cos_mean=np.nanmean(cos))
    save_csv(dest / 'outputs.csv', rows)
    np.savez(dest / 'dvm_fp32.npz', **pred)
    np.savez(dest / 'dvm_minus_caffe.npz', **errors)
    np.savez(dest / 'token_cosine.npz', **tokens)


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rope', choices=['trunc', 'round'], default='trunc')
    parser.add_argument('--endpoint', type=int, default=0)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--inputs-only', action='store_true')
    modes.add_argument('--replay', action='store_true', help='Read the saved raw output for this run')
    args = parser.parse_args()
    dest = ROOT / 'ai_analysis' / '108' / f'{args.rope}_ep{args.endpoint}'
    dest.mkdir(parents=True, exist_ok=True)
    feeds = load(ROOT / '108_feeds.npz')
    refs = load(ROOT / '108_visionout.npz')
    if not all(v.dtype == np.float32 and np.isfinite(v).all()
               for v in [*feeds.values(), *refs.values()]):
        raise ValueError('Expected finite FP32 feeds and references')
    if args.replay:
        raw = load(dest / 'dvm_int8.npz')
    else:
        quant = prepare(feeds, args.rope, dest)
        if args.inputs_only:
            return
        raw = infer(quant, args.endpoint)
        np.savez(dest / 'dvm_int8.npz', **raw)
    compare(raw, refs, dest)
    print('Saved to', dest)


if __name__ == '__main__':
    main()
