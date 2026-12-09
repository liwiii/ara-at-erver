import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from safetensors import safe_open
from transformers import AutoConfig, AutoProcessor

from vision_eval_common import DATA, HERE, MODEL, PROJECT, VISION, digest, save_json

sys.path.insert(0, str(PROJECT))
from eval_mmvet_onnx import frame_geometry


def main(count=10):
    torch.set_num_threads(2)
    (HERE / "images").mkdir(exist_ok=True)
    (HERE / "feeds").mkdir(exist_ok=True)
    config = AutoConfig.from_pretrained(MODEL, local_files_only=True).vision_config
    proc = AutoProcessor.from_pretrained(MODEL, local_files_only=True).image_processor
    table = pq.ParquetFile(DATA / "data/test-00000-of-00001.parquet")
    rows = next(table.iter_batches(batch_size=count, columns=["id", "image"])).to_pylist()
    samples = []
    for row in rows:
        b = row["image"]["bytes"]
        with Image.open(io.BytesIO(b)) as image:
            rgb = image.convert("RGB")
        size = tuple(max(1, round(384 * n / max(rgb.size))) for n in rgb.size)
        offset = tuple((384 - n) // 2 for n in size)
        frame = Image.new("RGB", (384, 384))
        frame.paste(rgb.resize(size, Image.Resampling.BICUBIC), offset)
        png = HERE / "images" / (row["id"] + ".png")
        frame.save(png)
        with Image.open(png) as inp:
            x = proc(images=[inp], return_tensors="pt")
        assert x.image_grid_thw.tolist() == [[1, 24, 24]]
        px = np.ascontiguousarray(x.pixel_values.numpy())
        assert px.shape == (576, 1536) and px.dtype == np.float32
        np.save(HERE / "feeds" / (row["id"] + ".npy"), px)
        samples.append(dict(id=row["id"], source=row["image"]["path"], source_sha256=digest(b),
                            original_wh=rgb.size, fitted_wh=size, offset_xy=offset,
                            png_sha256=digest(png.read_bytes()), pixel_sha256=digest(px.tobytes())))
    # Cross-check the historical sample selection when its baseline is available.
    baseline = DATA / "onnx_compare/comparison.json"
    if baseline.is_file():
        expected = json.loads(baseline.read_text())["results"][:len(samples)]
        assert [(r["id"], r["source_sha256"]) for r in samples] == [
            (r["id"], r["image_sha256"]) for r in expected
        ]
    geo = frame_geometry(torch.tensor([[1, 24, 24]]), config)
    np.savez(HERE / "feeds/geometry.npz", **geo)
    key = "model.visual.pos_embed.weight"
    index = json.loads((MODEL / "model.safetensors.index.json").read_text())
    with safe_open(MODEL / index["weight_map"][key], framework="pt") as f:
        pos = f.get_tensor(key)
    terms = pos[torch.from_numpy(geo["position_indices"])] * torch.from_numpy(geo["position_weights"]).to(pos.dtype)
    residual = (terms[0] + terms[1] + terms[2] + terms[3]).float().numpy()
    np.save(HERE / "feeds/position.npy", residual)
    rope = np.fromfile(VISION / "assets/vision_rope_table_float.bin", dtype="f4").reshape(576, 128)
    expected = np.concatenate([geo["rope_cos"][:, 0], geo["rope_sin"][:, 0]], axis=-1)
    save_json("inputs.json", dict(selection=f"first {count} test rows in parquet order",
              resize="bicubic fit, centered on black 384 x 384 RGB canvas", grid_thw=[1, 24, 24],
              pixels_shape=[576, 1536], pixel_dtype="float32", position_sha256=digest(residual.tobytes()),
              rope_max_abs=float(np.max(np.abs(rope - expected))), samples=samples))
    print("Prepared", len(samples), "samples with", len({r["pixel_sha256"] for r in samples}), "distinct pixel tensors.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare 384px MM-Vet inputs")
    parser.add_argument("--samples", type=int, choices=range(1, 11), default=10)
    main(parser.parse_args().samples)
