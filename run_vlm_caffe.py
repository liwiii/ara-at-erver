"""Evaluate the Ara2 Caffe language splits with their external FP32 KV cache."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import yaml

from qwen3_vl_caffe_splits import causal_mask
from run_vision_caffe import caffe, scales
from vision_eval_common import HEADS, PROJECT, save_arrays

LLM = PROJECT / "qwen3_vl_4b_out/kinara_llm/llm"


class Cache:
    def __init__(self):
        self.k = np.zeros((1024, 1024), np.float32)
        self.ks = np.zeros((1024, 16), np.float32)
        self.v = np.zeros_like(self.k)
        self.vs = np.zeros((16, 1024), np.float32)

    def append_value(self, position, projection):
        self.v[position] = projection.reshape(self.v.shape[1])
        group = position // 64
        block = self.v[group * 64 : (group + 1) * 64]
        self.vs[group] = scales(block.T).ravel()

    def store_prefill(self, blob, start, used, n):
        span = slice(start, start + used)
        group = start // 64
        self.k[span] = blob("k_norm_reshape_permute_rope_reshape_permute").reshape(
            n, 1024
        )[:used]
        self.ks[span] = blob(
            "k_norm_scale_reshape_permute_rope_reshape_permute"
        ).reshape(n, 16)[:used]
        self.v[span] = blob("v_proj_reshape_permute").reshape(n, 1024)[:used]
        groups = (used + 63) // 64
        self.vs[group : group + groups] = blob("v_proj_scale_reshape_permute").reshape(
            n // 64, 1024
        )[:groups]

    def store_decode(self, blob, start, diagnostic):
        group = start // 64
        block = slice(64 * group, 64 * (group + 1))
        self.k[start] = blob("k_norm_permute_rope").reshape(-1)
        self.ks[start] = blob("k_norm_scale_permute_rope").reshape(-1)
        projected_v = blob("v_proj_reshape").reshape(-1)
        prior = self.v[block].copy() if diagnostic is not None else None
        self.append_value(start, projected_v)
        if diagnostic is not None:
            slot = start % 64
            other = np.arange(64) != slot
            diagnostic.update(
                v_projection_norm=float(np.linalg.norm(projected_v)),
                v_slot=start,
                v_slot_max_abs_vs_projection=float(
                    np.max(np.abs(self.v[start] - projected_v))
                ),
                v_other_rows_max_abs_change=float(
                    np.max(np.abs(self.v[block][other] - prior[other]))
                ),
            )


def load_net(folder, *, fp32_decoder=False):
    path = folder / ("config_caffe_fp32.yaml" if fp32_decoder else "config_ara2.yaml")
    cfg = yaml.safe_load(path.read_text())["network"]
    net = caffe.Net(str(folder / cfg["network_file"]), caffe.TEST)
    net.copy_from(str(folder / cfg["model_file"]))
    return net


def write_blob(net, name, value):
    target = net.blobs[name].data
    target[...] = value.reshape(target.shape)


def legacy_chunk_attention(net, start, used):
    """Host-control diagnostic for the original SDK graph."""
    net.forward(start="past_keys", end="attention_softmax", qdq=0)
    scores = net.blobs["QxKt"].data[0]
    probs = net.blobs["attention_softmax"].data[0]
    probs.fill(0)
    for row in range(used):
        count = start + row + 1
        x = scores[:, row, :count]
        p = np.exp(x - x.max(axis=1, keepdims=True))
        probs[:, row, :count] = p / p.sum(axis=1, keepdims=True)
    names = list(net._layer_names)
    net.forward(start=names[names.index("attention_softmax") + 1], qdq=0)


def attention_probe(blob, start, used):
    p = blob("attention_softmax")[0]
    records = []
    for j in sorted({0, used - 1}):
        active = np.flatnonzero(p[0, j] > 0)
        target = start + j + 1
        scores = blob("QxKt")[0, :, j, :target].astype(np.float64)
        expected = np.exp(scores - scores.max(axis=-1, keepdims=True))
        expected /= expected.sum(axis=-1, keepdims=True)
        records.append(
            dict(
                local_row=j,
                expected_keys=target,
                head0_last_nonzero=int(active[-1]) if active.size else -1,
                causal_softmax_max_abs=float(
                    np.max(np.abs(p[:, j, :target] - expected))
                ),
            )
        )
    return dict(start=start, valid_till=start + used, rows=records)


class Decoder:
    def __init__(self, host_control=False):
        self.host_control = host_control
        self.nets = {}
        self.head = None
        self.embed = np.memmap(
            LLM / "assets/embedding_table_float.bin",
            mode="r",
            dtype="f4",
            shape=(151936, 2560),
        )

    def layer(self, i, prompt):
        key = (i, prompt)
        if key not in self.nets:
            mode = "prmpt_prc_128" if prompt else "tkn_gen_1024"
            self.nets[key] = load_net(
                LLM / mode / f"split_{i}", fp32_decoder=not self.host_control
            )
        return self.nets[key]

    def layer_forward(
        self, i, state, h, rope, start, used, prompt, deep, diagnostic, mask=None
    ):
        net = self.layer(i, prompt)

        def blob(name):
            return net.blobs[name].data

        n = len(h)
        write_blob(net, "input_ids_embedded", h)
        write_blob(net, "input_ids_embedded_scale", scales(h))
        write_blob(net, "position_ids_embedded", rope)
        valid = start + used
        if prompt and not self.host_control:
            write_blob(net, "causal_mask", mask)
        else:
            blob("valid_till").fill(valid)
        if prompt and i < 3:
            write_blob(net, "deepstack_input_ids_embedded", deep[i])
            write_blob(net, "deepstack_input_ids_embedded_scale", scales(deep[i]))
        if not prompt and self.host_control:
            group = start // 64
            block = slice(64 * group, 64 * (group + 1))
            write_blob(net, "past_values_requant", state.v[block])
            write_blob(net, "past_values_requant_scale", state.vs[group])
        # K/V are outputs that must be reinserted into the external inputs before attention.
        end = (
            "q_norm_reshape_permute_rope"
            if prompt
            else "q_norm_scale_permute_rope_reshape"
        )
        net.forward(end=end, qdq=0)
        if prompt:
            state.store_prefill(blob, start, used, n)
        else:
            state.store_decode(blob, start, diagnostic)
        for name, arr in (
            ("past_keys", state.k),
            ("past_keys_scale", state.ks),
            ("past_values", state.v),
            ("past_values_scale", state.vs),
        ):
            blob(name)[0, 0, : len(arr)] = arr
        if prompt and self.host_control and start:
            legacy_chunk_attention(net, start, used)
        else:
            net.forward(start="past_keys", qdq=0)
        if diagnostic is not None:
            diagnostic.update(attention_probe(blob, start, used))
        return (
            blob("deepstack_residual" if prompt and i < 3 else "mlp_residual")
            .reshape(n, 2560)
            .copy()
        )

    def logits(self, h):
        if self.head is None:
            self.head = load_net(LLM / "lmhead/split_36")
        write_blob(self.head, "input_ids_embedded", h)
        write_blob(self.head, "input_ids_embedded_scale", scales(h))
        return self.head.forward(qdq=0)["lm_head"].reshape(-1).copy()

    def prefill(self, ids, rows, rope, features, diag):
        length = len(ids)
        emb = self.embed[ids].copy()
        emb[rows] = features["image_embeds"]
        aux = np.zeros((3, length, 2560), np.float32)
        for i in range(3):
            aux[i, rows] = features[f"deepstack_{i}"]
        state = [Cache() for _ in range(36)]
        for start in range(0, length, 128):
            used = min(128, length - start)
            h = np.zeros((128, 2560), np.float32)
            h[:used] = emb[start : start + used]
            deep = np.zeros((3, 128, 2560), np.float32)
            deep[:, :used] = aux[:, start : start + used]
            pos = np.zeros((128, 256), np.float32)
            pos[:used] = rope[start : start + used]
            mask = None
            if not self.host_control:
                chunk_rows, context = (
                    self.layer(0, True).blobs["causal_mask"].data.shape
                )
                mask = causal_mask(start, used, chunk_rows, context)
            probe = {}
            for i in range(36):
                h = self.layer_forward(
                    i,
                    state[i],
                    h,
                    pos,
                    start,
                    used,
                    True,
                    deep,
                    probe if i == 0 else None,
                    mask,
                )
            diag["prefill"].append(probe)
            print("prefill chunk", start, "valid", used, flush=True)
        return state, self.logits(h[used - 1])

    def decode(self, state, token, pos, start, probe):
        h = self.embed[[token]]
        for i in range(36):
            h = self.layer_forward(
                i, state[i], h, pos, start, 1, False, None, probe if i == 0 else None
            )
        return self.logits(h[0])


def evaluate(model, run, row, dest):
    name = row["id"]
    with (
        np.load(run / "language_inputs" / f"{name}.npz") as x,
        np.load(run / "caffe" / f"{name}.npz") as v,
    ):
        ids, rows, rope = x["ids"], x["image_rows"], x["rope"]
        features = {k: v[k] for k in HEADS}
    with np.load(run / "onnx_language" / f"{name}.npz") as ref:
        ref_choices = ref["next_ids"]
    steps = len(ref_choices) - 1
    length = len(ids)
    if length + steps > 1024:
        raise ValueError(f"{name} exceeds the 1024-token decode split")
    diag = dict(prefill=[], decode={})
    state, first = model.prefill(ids, rows, rope, features, diag)

    def decode_steps(cache, prefix=None):
        scores = [first]
        for k in range(steps):
            pos = length + k
            token = scores[-1].argmax() if prefix is None else prefix[k]
            probe = diag["decode"] if k == 0 and prefix is None else None
            scores.append(model.decode(cache, int(token), rope[pos], pos, probe))
        return np.stack(scores)

    # Both trajectories start from the same Caffe prefill cache.
    free = decode_steps(copy.deepcopy(state))
    free_ids = free.argmax(axis=1)
    forced = free
    if not np.array_equal(free_ids[:steps], ref_choices[:steps]):
        forced = decode_steps(state, ref_choices)
    (dest / (name + ".json")).write_text(json.dumps(diag, indent=2))
    save_arrays(
        dest / (name + ".npz"),
        free_logits=free,
        forced_logits=forced,
        next_ids=free_ids,
    )
    print(name, "generated", free_ids[:steps].tolist(), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int)
    p.add_argument(
        "--host-control",
        action="store_true",
        help="Diagnostic FP32 host causal mask and projected V cache",
    )
    args = p.parse_args()
    run = args.run.resolve()
    dest = run / (
        "caffe_language_host_control" if args.host_control else "caffe_language"
    )
    dest.mkdir(exist_ok=True)
    caffe.set_mode_cpu()
    rows = json.loads((run / "prompts.json").read_text())
    stop = len(rows) if args.stop is None else args.stop
    if not 0 <= args.start < stop <= len(rows):
        p.error(f"Expected 0 <= start < stop <= {len(rows)}")
    model = Decoder(args.host_control)
    for row in rows[args.start : stop]:
        evaluate(model, run, row, dest)


if __name__ == "__main__":
    main()
