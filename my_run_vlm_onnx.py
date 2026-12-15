import torch
import json
from PIL import Image
from pathlib import  Path
from types import SimpleNamespace
import numpy as np
import onnxruntime as ort

from transformers import AutoConfig, AutoProcessor
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLModel,
    Qwen3VLTextRotaryEmbedding,
)
import ipdb

# 以下两个参数需要手工设置下，一个是参与测试的序号，一个是指定最长的decode长度
CASES = (108,)
DECODE_STEPS = 512

PROJ_HOME = Path("/ve-remi-dmz-dmz-sh-nas01/data/xai/liwiii/my-ara-proj")
HF_DIR = PROJ_HOME.parents[0] / "hf_models/Qwen/Qwen3-VL-4B-Instruct/"
DATA_DIR = PROJ_HOME / "whyu_mm-vet/caffe_compare/runs/20261210-013804-0vj243kj/"
ONNX_DIR = PROJ_HOME / "whyu_mm-vet/onnx_compare/"
IMG_DIR= PROJ_HOME / "whyu_mm-vet/images/"
DATA_JSON = PROJ_HOME / "whyu_mm-vet/mm-vet.json"

def frame_geometry(grid, cfg):
    t, h, w = map(int, grid[0])
    if t != 1 or len(grid) != 1:
        raise ValueError("Expected a single image")
    side = int(cfg.num_position_embeddings**0.5)
    merge = cfg.spatial_merge_size
    row, col = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")

    def packed(x):
        return x.reshape(h // merge, merge, w // merge, merge).permute(0, 2, 1, 3).reshape(-1)

    row, col = packed(row), packed(col)
    rh = torch.linspace(0, side - 1, h)[row]
    cw = torch.linspace(0, side - 1, w)[col]
    r0, c0 = rh.long(), cw.long()
    r1, c1 = (r0 + 1).clamp(max=side - 1), (c0 + 1).clamp(max=side - 1)
    dr, dc = rh - r0, cw - c0
    idx = torch.stack((r0 * side + c0, r0 * side + c1, r1 * side + c0, r1 * side + c1))
    weights = torch.stack(((1 - dr) * (1 - dc), (1 - dr) * dc, dr * (1 - dc), dr * dc))
    dim = cfg.hidden_size // cfg.num_heads
    inv = 1.0 / (10000.0 ** (torch.arange(0, dim // 2, 2).float() / (dim // 2)))
    freq = torch.cat((row[:, None] * inv, col[:, None] * inv), -1).repeat(1, 2)
    return dict(
        position_indices=idx.numpy(),
        position_weights=weights.bfloat16().float().numpy()[:, :, None],
        rope_cos=freq.cos().numpy()[:, None, :],
        rope_sin=freq.sin().numpy()[:, None, :],
    )

if __name__ == "__main__":
    proc = AutoProcessor.from_pretrained(HF_DIR, local_files_only=True)
    cfg = AutoConfig.from_pretrained(HF_DIR, local_files_only=True)
    rotary = Qwen3VLTextRotaryEmbedding(cfg.text_config)

    with open(DATA_JSON, 'r') as J:
        json_data = json.load(J)

    # 初始化onnxruntime
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 32
    opts.inter_op_num_threads = 1

    # 初始化llm onnx ort
    llm_net = ort.InferenceSession(
        str(ONNX_DIR / "llm/llm.onnx"),
        opts,
        providers=["CUDAExecutionProvider"],
    )
    past_names = [f"past_{k}_{i}" for i in range(cfg.text_config.num_hidden_layers) for k in ("k", "v")]
    outputs = ["logits"] + [name.replace("past_", "present_", 1) for name in past_names]

    # 初始化vison onnx ort
    vision_net = ort.InferenceSession(
        str(ONNX_DIR / "vision/vision.onnx"),
        opts,
        providers=["CUDAExecutionProvider"],
    )

    vision_outputs = {
        "image_embeds": "qwen3_vl_merger_mlp_fc2_reshape_permute",
        **{f"deepstack_{i}": f"qwen3_vl_deepstack_merger_{block}_mlp_fc2_reshape_permute"
           for i, block in enumerate((5, 11, 17))},
    }

    # 准备输入数据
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
        with Image.open(IMG_DIR / f"v1_{ind}.jpg") as image:
            rgb = image.convert("RGB")
            size = tuple(max(1, round(384 * n / max(rgb.size))) for n in rgb.size)
            offset = tuple((384 - n) // 2 for n in size)
            frame = Image.new("RGB", (384, 384))
            frame.paste(rgb.resize(size, Image.Resampling.BICUBIC), offset)
            # x = proc(text=[prompt], images=[image], return_tensors="pt")
            x = proc(text=[prompt], images=[frame], return_tensors="pt")
            '''
            input_ids torch.Size([1, 668]) torch.int64
            attention_mask torch.Size([1, 668]) torch.int64
            pixel_values torch.Size([2604, 1536]) torch.float32
            image_grid_thw torch.Size([1, 3]) torch.int64
            '''

            '''
            执行路径 -> 原始图像PIL.Image ->
            transformers/image_processing_utils_fast.py(633) ->
            transformers/image_processing_utils_fast.py(548) ->
            transformers/image_utils.py(210) ->
            transformers/image_processing_utils_fast.py(635) ->
               * do_convert_rgb = True
               * input_data_format = None
            transformers/image_processing_utils_fast.py(640) ->
            transformers/image_processing_utils_fast.py(574)

            raw: <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=1000x667 at 0x7FC025EC2AE0>
            to tensor: torch.Size([3, 667, 1000]) uint8

            transformers/models/qwen2_vl/image_processing_qwen2_vl_fast.py(182)
            <InterpolationMode.BICUBIC: 'bicubic'>

            resize img tensor to nearest 32 factor
            [667, 1000] -> [672, 992]

            (229)
            'patches' from uint8(0, 256) normalizes to float(0.0, 1.0)
            (236)
            patches is same as repeats, whose shape is torch.Size([1, 1, 3, 672, 992])
            after concat
            patches shape is torch.Size([1, 2, 3, 672, 992])

            patch_size is 16
            grid_h, grid_w = 672/16, 992/16 = 42, 62

            (242)
            patches = patches.view(
                batch_size,
                grid_t,
                temporal_patch_size,
                channel,
                grid_h // merge_size,
                merge_size,
                patch_size,
                grid_w // merge_size,
                merge_size,
                patch_size,
            )
            merge_size = 2, patch_size = 16
            torch.Size([1, 2, 3, 672, 992]) -> torch.Size([1, 1, 2, 3, 21, 2, 16, 31, 2, 16])

            (256)
            patches = patches.permute(0, 1, 4, 7, 5, 8, 3, 2, 6, 9)
            (batch, grid_t, grid_h, grid_w, merge_h, merge_w, channel, temp_patch_size, patch_h, patch_w)
            torch.Size([1, 1, 2, 3, 21, 2, 16, 31, 2, 16]) -> torch.Size([1, 1, 21, 31, 2, 2, 3, 2, 16, 16])

            (257)
            flatten_patches = patches.reshape(
                batch_size, -> 1
                grid_t * grid_h * grid_w, -> 1 * 42 * 62 = 2604
                channel * temporal_patch_size * patch_size * patch_size, -> 3 * 2 * 16 * 16 = 1536
            )
            '''
        ids = x.input_ids[0].numpy()  # (668,)
        image_rows = np.flatnonzero(ids == cfg.image_token_id)  # (651,)
        pos, delta = Qwen3VLModel.get_rope_index(
                SimpleNamespace(config=cfg),
                x.input_ids,
                image_grid_thw=x.image_grid_thw,
                attention_mask=x.attention_mask,
        )
        '''
        pos ->
        torch.Size([3, 1, 668])
        tensor([[[ 0,  1,  2,  ..., 45, 46, 47]],
                [[ 0,  1,  2,  ..., 45, 46, 47]],
                [[ 0,  1,  2,  ..., 45, 46, 47]]])

        delta -> tensor([[-620]])
        '''
        future = (
            (torch.arange(len(ids), len(ids) + DECODE_STEPS) + int(delta.item()))
            .view(1, 1, -1)
            .expand(3, 1, -1)
        )
        '''
        future ->
        torch.Size([3, 1, 10])
        tensor([[[48, 49, 50, 51, 52, 53, 54, 55, 56, 57]],
                [[48, 49, 50, 51, 52, 53, 54, 55, 56, 57]],
                [[48, 49, 50, 51, 52, 53, 54, 55, 56, 57]]])
        '''
        cos, sin = rotary(
                torch.empty((), dtype=torch.bfloat16),
                torch.cat((pos, future), dim=-1)
        )
        # shape is torch.Size([1, 678, 128])
        rope = torch.cat((cos, sin), dim=-1)[0].float().numpy()
        # (678, 256)

        # vision onnx的推理：
        vision_feeds = frame_geometry(x.image_grid_thw, cfg.vision_config)
        vision_feeds["pixel_values"] = x['pixel_values'].numpy()
        '''
        dict_keys(['position_indices', 'position_weights', 'rope_cos', 'rope_sin', 'pixel_values'])
        int64 (4, 2604)
        float32 (4, 2604, 1)
        float32 (2604, 1, 64)
        float32 (2604, 1, 64)
        float32 (2604, 1536)
        '''
        vision_res = vision_net.run(list(vision_outputs), vision_feeds)
        # ipdb.set_trace()
        '''
        输出：
        dict_keys(['image_embeds', 'deepstack_0', 'deepstack_1', 'deepstack_2'])
        float32 (651, 2560)
        float32 (651, 2560)
        float32 (651, 2560)
        float32 (651, 2560)
        '''

        # LLM onnx的推理：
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
            logits, *present = llm_net.run(outputs, feed)
            return logits[0], present

        text_config = cfg.text_config

        # prefill阶段
        plength = len(ids)  # prefill的总长度 -> 668
        image_rows = image_rows[:, None]  # (651,) -> (651,1)
        empty = np.empty((text_config.num_key_value_heads, 0, text_config.head_dim), np.float32)
        mask = np.triu(np.full((plength, plength), -1e30, np.float32), k=1)
        first, cache = forward(
            ids,
            rope[:plength],
            image_rows,
            dict(zip(list(vision_outputs), vision_res)),
            mask,
            [empty] * len(past_names)
        )
        '''
        first -> (151936,) float32
        cache -> len(72) list -> (8, 668, 128) each, float32
        '''

        # decode阶段
        scores = [first]
        empty_vision = dict(zip(list(vision_outputs), [v[:0] for v in vision_res]))
        for pos in range(plength, plength + DECODE_STEPS):
            token = np.array([scores[-1].argmax()], dtype=np.int64)
            mask = np.zeros((1, pos + 1), np.float32)
            # print(f"pos start -> {pos}")
            logits, cache = forward(
                token,
                rope[pos : pos + 1],
                image_rows[:0],
                empty_vision,
                mask,
                cache
            )
            # print(f"pos end -> {pos}")
            scores.append(logits)
            if logits.argmax() == text_config.eos_token_id:
                break

        # 统计结果
        logits = np.stack(scores)  # (DECODE_STEPS+1, 151936)
        ids = logits.argmax(axis=1)
        decoded_text = proc.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        print(f"Resuts for index {ind}")
        print(ids)
        print(decoded_text)
        '''
        ref: onnx output:
        [ 28715    389    279   2168   3897     11   1052    525   3070  19789
           1251    334  11699   1495    382     12   1527  28820    883    374
          46313    389    279  26148     11  36063    624     12    362  14650
           5220    320  14282    264  92461    476  28098      8    374  48348
            916   1435     11   1083  46313    389    279  26148     11    438
           1340    374   9963    806   1424    323   7952    311    387  45827
            476  68030   1435    382  20629   7775    525  46313    389    279
           1852  26148     11    773    279   2790   1372    315   1251  11699
           1495    374   3070     17    334     13 151645]
        '''
