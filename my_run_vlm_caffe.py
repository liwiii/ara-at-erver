from pathlib import  Path
import sys
PROJ_HOME = Path("/ve-remi-dmz-dmz-sh-nas01/data/xai/liwiii/my-ara-proj")
sys.path += [str(PROJ_HOME / "dv2/python"), str(PROJ_HOME / "dv2/python/caffe/proto")]

import yaml, json
import numpy as np
from safetensors import safe_open
import torch
from PIL import Image
from transformers import AutoConfig, AutoProcessor
from my_run_vlm_onnx import frame_geometry
import caffe

import ipdb

CASES = (108,)

VISION_CAFFE_DIR = PROJ_HOME / "qwen3_vl_4b_out/kinara_llm/vision/"
VISION_SPLIT_DIR = VISION_CAFFE_DIR / "vision/default_split/"
HF_DIR = PROJ_HOME.parents[0] / "hf_models/Qwen/Qwen3-VL-4B-Instruct/"
DATA_JSON = PROJ_HOME / "whyu_mm-vet/mm-vet.json"
IMG_DIR= PROJ_HOME / "whyu_mm-vet/images/"

vision_outputs = {
    "image_embeds": "qwen3_vl_merger_mlp_fc2_reshape_permute",
    **{f"deepstack_{i}": f"qwen3_vl_deepstack_merger_{block}_mlp_fc2_reshape_permute"
           for i, block in enumerate((5, 11, 17))},
}

def scales(x):
    groups = x.reshape(*x.shape[:-1], -1, 64)
    peak = np.abs(groups).max(axis=-1)
    return np.where(peak == 0, 0, 6 - np.floor(np.log2(np.where(peak == 0, 1, peak)))).astype("f4")

if __name__ == "__main__":
    vision_cfg = AutoConfig.from_pretrained(HF_DIR, local_files_only=True).vision_config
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

    # 准备输入数据
    proc = AutoProcessor.from_pretrained(HF_DIR, local_files_only=True)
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
        with Image.open(IMG_DIR / f"v1_{ind}.jpg") as image:
            # x = proc(text=[prompt], images=[image], return_tensors="pt")
            rgb = image.convert("RGB")
        size = tuple(max(1, round(384 * n / max(rgb.size))) for n in rgb.size)
        offset = tuple((384 - n) // 2 for n in size)
        frame = Image.new("RGB", (384, 384))
        frame.paste(rgb.resize(size, Image.Resampling.BICUBIC), offset)
        x = proc.image_processor(images=[frame], return_tensors="pt")['pixel_values'].numpy()[None, None]  # (1,1,576,1536)
        feeds.update(vision_input=x, vision_input_scale=scales(x))
        # ipdb.set_trace()

        for name, arr in feeds.items():
            buf = net.blobs[name].data
            # ipdb.set_trace()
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
        # ipdb.set_trace()
        for name, blob in vision_outputs.items():
            arr = outputs[blob]
            assert arr.shape == (1, 1, 144, 2560) and np.isfinite(arr).all()
            values[name] = arr[0, 0]
        ipdb.set_trace()
