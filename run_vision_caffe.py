import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from vision_eval_common import HEADS, HERE, PROJECT, SPLIT, VISION, pixels, samples

os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
os.environ.setdefault("GLOG_minloglevel", "2")
sys.path[:0] = [str(PROJECT / "dv2/python"), str(PROJECT / "dv2/python/caffe/proto")]
import caffe


def scales(x):
    groups = x.reshape(*x.shape[:-1], -1, 64)
    peak = np.abs(groups).max(axis=-1)
    return np.where(peak == 0, 0, 6 - np.floor(np.log2(np.where(peak == 0, 1, peak)))).astype("f4")


def main(dest=HERE / "caffe"):
    dest.mkdir(parents=True, exist_ok=True)
    caffe.set_mode_cpu()
    cfg = yaml.safe_load((SPLIT / "config_ara2.yaml").read_text())["network"]
    print("Loading", cfg["model_file"], flush=True)
    net = caffe.Net(cfg["network_file"], caffe.TEST)
    net.copy_from(cfg["model_file"])
    position = np.load(HERE / "feeds/position.npy")[None, None]
    rope = np.fromfile(VISION / "assets/vision_rope_table_float.bin", dtype="f4").reshape(1, 1, 576, 128)
    feeds = {"rope_table": rope, "vision_post_patch_embed_residual_input": position,
             "vision_post_patch_embed_residual_input_scale": scales(position)}
    for i, row in enumerate(samples()):
        start = time.monotonic()
        x = pixels(row)[None, None]
        feeds.update(vision_input=x, vision_input_scale=scales(x))
        assert set(feeds) == set(net.inputs)
        for name, arr in feeds.items():
            buf = net.blobs[name].data
            assert buf.shape == arr.shape and buf.dtype == arr.dtype
            buf[...] = arr
        outputs = net.forward(qdq=0)
        values = {}
        for name, blob in HEADS.items():
            arr = outputs[blob]
            assert arr.shape == (1, 1, 144, 2560) and np.isfinite(arr).all()
            values[name] = arr[0, 0]
        np.savez(dest / (row["id"] + ".npz"), **values)
        if i == 0:
            prefix = "qwen3_vl_attn_block_0_"
            layers = {"patch": "qwen3_vl_patch_embed_artificial_conv1d_reshape_permute",
                      "patch_plus_pos": "qwen3_vl_post_patch_embed_residual",
                      "norm1": prefix + "lnorm1", "attn_residual": prefix + "residual_add",
                      "norm2": prefix + "lnorm2"}
            for j in range(24):
                layers[f"block_{j}"] = f"qwen3_vl_attn_block_{j}_final_add"
            probes = {k: net.blobs[v].data.copy().reshape(576, 1024) for k, v in layers.items()
                      if net.blobs[v].data.shape == (1, 1, 576, 1024)}
            assert len(layers) == len(probes), {k: net.blobs[v].data.shape for k,v in layers.items()}
            np.savez(dest / "first_image_layers.npz", **probes)
        print(row["id"], f"{time.monotonic() - start:.2f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=HERE / "caffe")
    main(parser.parse_args().output_dir)
