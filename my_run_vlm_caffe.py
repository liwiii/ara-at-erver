from pathlib import  Path
import sys
PROJ_HOME = Path("/ve-remi-dmz-dmz-sh-nas01/data/xai/liwiii/my-ara-proj")
sys.path += [str(PROJ_HOME / "dv2/python"), str(PROJ_HOME / "dv2/python/caffe/proto")]

import yaml, json
import numpy as np
from safetensors import safe_open
import torch
from PIL import Image
from types import SimpleNamespace
from transformers import AutoConfig, AutoProcessor
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLModel,
    Qwen3VLTextRotaryEmbedding,
)
from my_run_vlm_onnx import frame_geometry
import caffe

import ipdb

CASES = (108,)
DECODE_STEPS = 512

LLM_CAFFE_DIR = PROJ_HOME / "qwen3_vl_4b_out/kinara_llm/llm/"
VISION_CAFFE_DIR = PROJ_HOME / "qwen3_vl_4b_out/kinara_llm/vision/"
VISION_SPLIT_DIR = VISION_CAFFE_DIR / "vision/default_split/"
HF_DIR = PROJ_HOME.parents[0] / "hf_models/Qwen/Qwen3-VL-4B-Instruct/"
DATA_JSON = PROJ_HOME / "whyu_mm-vet/mm-vet.json"
IMG_DIR= PROJ_HOME / "whyu_mm-vet/images/"

# TODO: remove in the future
RUN_DIR = PROJ_HOME / "whyu_mm-vet/caffe_compare/vlm_prefill_decode_20261209_094909_POQjFU/"

VISION_OUTPUTS = {
    "image_embeds": "qwen3_vl_merger_mlp_fc2_reshape_permute",
    **{f"deepstack_{i}": f"qwen3_vl_deepstack_merger_{block}_mlp_fc2_reshape_permute"
           for i, block in enumerate((5, 11, 17))},
}

def scales(x):
    groups = x.reshape(*x.shape[:-1], -1, 64)
    peak = np.abs(groups).max(axis=-1)
    return np.where(peak == 0, 0, 6 - np.floor(np.log2(np.where(peak == 0, 1, peak)))).astype("f4")

def causal_mask(start, used, rows, context):
    """Additive mask for a padded query chunk and the full external K cache."""
    if not (0 < used <= rows and 0 <= start <= context - used):
        raise ValueError(
            f"Invalid chunk start={start}, used={used}, shape={(rows, context)}"
        )
    counts = start + np.minimum(np.arange(1, rows + 1), used)
    return np.where(
        np.arange(context) < counts[:, None], np.float32(0), np.float32(-1e30)
    )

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
        # ipdb.set_trace()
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
            LLM_CAFFE_DIR / "assets/embedding_table_float.bin",
            mode="r",
            dtype="f4",
            shape=(151936, 2560),
        )

    def layer(self, i, prompt):
        key = (i, prompt)
        if key not in self.nets:
            mode = "prmpt_prc_128" if prompt else "tkn_gen_1024"
            #if mode == 'tkn_gen_1024':
            #    ipdb.set_trace()
            self.nets[key] = load_net(
                LLM_CAFFE_DIR / mode / f"split_{i}", fp32_decoder=not self.host_control
            )
        return self.nets[key]

    def layer_forward(
        self, i, state, h, rope, start, used, prompt, deep, diagnostic, mask=None
    ):
        net = self.layer(i, prompt)
        # ipdb.set_trace()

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
            self.head = load_net(LLM_CAFFE_DIR / "lmhead/split_36")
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


if __name__ == "__main__":
    hf_cfg = AutoConfig.from_pretrained(HF_DIR, local_files_only=True)
    rotary = Qwen3VLTextRotaryEmbedding(hf_cfg.text_config)
    proc = AutoProcessor.from_pretrained(HF_DIR, local_files_only=True)
    vision_cfg = hf_cfg.vision_config
    geo = frame_geometry(torch.tensor([[1, 24, 24]]), vision_cfg)
    '''
    geo ->
    position_indices (4, 576) int64
    position_weights (4, 576, 1) float32
    rope_cos (576, 1, 64) float32
    rope_sin (576, 1, 64) float32
    '''

    key = "model.visual.pos_embed.weight"
    index = json.loads((HF_DIR / "model.safetensors.index.json").read_text())
    with safe_open(HF_DIR / index["weight_map"][key], framework="pt") as f:
        pos = f.get_tensor(key)
    terms = pos[torch.from_numpy(geo["position_indices"])] * torch.from_numpy(geo["position_weights"]).to(pos.dtype)
    position = (terms[0] + terms[1] + terms[2] + terms[3]).float().numpy()
    position = position[None, None]  # -> "feeds/position.npy" (1, 1, 576, 1024)
    rope = np.fromfile(VISION_CAFFE_DIR / "assets/vision_rope_table_float.bin", dtype="f4").reshape(1, 1, 576, 128)
    feeds = {
        "rope_table": rope,
        "vision_post_patch_embed_residual_input": position,
        "vision_post_patch_embed_residual_input_scale": scales(position)
    }

    caffe.set_mode_cpu()  # GPU mode 用不了
    cfg = yaml.safe_load((VISION_SPLIT_DIR / "config_ara2.yaml").read_text())["network"]
    net = caffe.Net(cfg["network_file"], caffe.TEST)
    net.copy_from(cfg["model_file"])  # load big (weight) file

    llm_model = Decoder()  # caffe prefill model
    # 准备输入数据
    with open(DATA_JSON, 'r') as J:
        json_data = json.load(J)
    for ind in CASES:
        msg = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": json_data[ind]["question"]},
                ],
            }
        ]
        prompt = proc.apply_chat_template(
            msg, tokenize=False, add_generation_prompt=True
        )
        # '<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>How many people are sitting down?<|im_end|>\n<|im_start|>assistant\n'

        # vision caffe 推理
        with Image.open(IMG_DIR / f"v1_{ind}.jpg") as image:
            # x = proc(text=[prompt], images=[image], return_tensors="pt")
            rgb = image.convert("RGB")
        size = tuple(max(1, round(384 * n / max(rgb.size))) for n in rgb.size)
        offset = tuple((384 - n) // 2 for n in size)
        frame = Image.new("RGB", (384, 384))
        frame.paste(rgb.resize(size, Image.Resampling.BICUBIC), offset)
        # x = proc.image_processor(images=[frame], return_tensors="pt")['pixel_values'].numpy()[None, None]  # (1,1,576,1536)
        x = proc(text=[prompt], images=[frame], return_tensors="pt")
        '''
        input_ids torch.Size([1, 161]) torch.int64
        attention_mask torch.Size([1, 161]) torch.int64
        pixel_values torch.Size([576, 1536]) torch.float32
        image_grid_thw torch.Size([1, 3]) torch.int64 -> force tensor([[ 1, 24, 24]])
        '''
        x_pixel = x['pixel_values'].numpy()[None, None]
        feeds.update(
            vision_input=x_pixel,
            vision_input_scale=scales(x_pixel)
        )

        for name, arr in feeds.items():
            buf = net.blobs[name].data
            assert buf.shape == arr.shape and buf.dtype == arr.dtype
            buf[...] = arr
        outputs = net.forward(qdq=0)
        '''
        qwen3_vl_merger_mlp_fc2_scale_reshape_permute (1, 1, 144, 40) float32
        qwen3_vl_deepstack_merger_11_mlp_fc2_scale_reshape_permute (1, 1, 144, 40) float32
        qwen3_vl_deepstack_merger_11_mlp_fc2_reshape_permute (1, 1, 144, 2560) float32
        qwen3_vl_deepstack_merger_5_mlp_fc2_reshape_permute (1, 1, 144, 2560) float32
        qwen3_vl_deepstack_merger_17_mlp_fc2_reshape_permute (1, 1, 144, 2560) float32
        qwen3_vl_merger_mlp_fc2_reshape_permute (1, 1, 144, 2560) float32
        qwen3_vl_deepstack_merger_17_mlp_fc2_scale_reshape_permute (1, 1, 144, 40) float32
         qwen3_vl_deepstack_merger_5_mlp_fc2_scale_reshape_permute (1, 1, 144, 40) float32
        '''
        values = {}
        for name, blob in VISION_OUTPUTS.items():
            arr = outputs[blob]
            assert arr.shape == (1, 1, 144, 2560) and np.isfinite(arr).all()
            values[name] = arr[0, 0]
        # values is `features` in run_vlm_caffe.py
        # dict_keys(['image_embeds', 'deepstack_0', 'deepstack_1', 'deepstack_2'])
        # 注意这里caffe vision encoder 输出的scale没有放到values中

        # 处理LLM部分的输入
        ids = x.input_ids[0].numpy()  # (668,)
        image_rows = np.flatnonzero(ids == hf_cfg.image_token_id)  # (651,)
        pos, delta = Qwen3VLModel.get_rope_index(
                SimpleNamespace(config=hf_cfg),
                x.input_ids,
                image_grid_thw=x.image_grid_thw,
                attention_mask=x.attention_mask,
        )
        '''
        pos ->
        torch.Size([3, 1, 161])
        '''
        future = (
            (torch.arange(len(ids), len(ids) + DECODE_STEPS) + int(delta.item()))
            .view(1, 1, -1)
            .expand(3, 1, -1)
        )
        cos, sin = rotary(
                torch.empty((), dtype=torch.bfloat16),
                torch.cat((pos, future), dim=-1)
        )
        rope = torch.cat((cos, sin), dim=-1)[0].float().numpy()

        # prefill
        diag = dict(prefill=[], decode={})
        state, first = llm_model.prefill(ids, image_rows, rope, values, diag)

        # decode
        def decode_steps(cache):
            scores = [first]
            for k in range(DECODE_STEPS):
                pos = len(ids) + k
                token = scores[-1].argmax()
                if token == hf_cfg.text_config.eos_token_id:
                    break
                print(f"ind:{k}, prev token: {token}", flush=True)
                probe = diag["decode"] if k == 0 else None
                scores.append(llm_model.decode(cache, int(token), rope[pos], pos, probe))
            return np.stack(scores)

        decoded_logits = decode_steps(state).argmax(axis=1)
        decoded_text = proc.decode(decoded_logits, skip_special_tokens=False, clean_up_tokenization_spaces=False)

        print(decoded_logits)
        print(decoded_text)
