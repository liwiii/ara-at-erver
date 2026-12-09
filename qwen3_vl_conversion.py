"""Qwen3-VL-4B host adapter for the NXP SDK."""
from contextlib import ExitStack
import json
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml

UTILS = Path(__file__).resolve().parent / "dv2/utils"
COMPILER = UTILS / "llm_compiler"
sys.path.extend(map(str, (UTILS, COMPILER, COMPILER / "convert_to_onnx_llm")))


def checkpoint(model):
    config = json.loads((model / "config.json").read_text())
    text = config["text_config"]
    if (config["architectures"] != ["Qwen3VLForConditionalGeneration"]
            or (text["num_hidden_layers"], text["hidden_size"]) != (36, 2560)):
        raise ValueError(f"Expected Qwen3-VL-4B checkpoint at {model}")
    return config


def extract_embeddings(model, out):
    import torch
    from safetensors import safe_open

    config = checkpoint(model)["text_config"]
    key = "model.language_model.embed_tokens.weight"
    index = model / "model.safetensors.index.json"
    shard = (model / json.loads(index.read_text())["weight_map"][key]
             if index.exists() else model / "model.safetensors")
    with safe_open(shard, framework="pt", device="cpu") as tensors:
        weight = tensors.get_tensor(key)
        expected = (config["vocab_size"], config["hidden_size"])
        if tuple(weight.shape) != expected:
            raise ValueError(f"Invalid embedding shape {weight.shape}, expected {expected}")
        out.mkdir(parents=True, exist_ok=True)
        target = out / "embed_tokens_qwen_vl_instruct.pt"
        with NamedTemporaryFile(dir=out, delete=False) as temp:
            try:
                torch.save(weight, temp)
                temp.close()
                os.replace(temp.name, target)
            finally:
                Path(temp.name).unlink(missing_ok=True)
    print(f"Saved {target} {expected} {weight.dtype}", flush=True)


def export_onnx(model, out, config):
    from ort_genai.May2026.models.builder import create_model

    hf = checkpoint(model)
    count = hf["text_config"]["num_hidden_layers"]
    rope = config.get("rope", {}).get("vl_rope_type", "IMAGE")
    if rope not in {"IMAGE", "VIDEO", "MULTI_ROPE"}:
        raise ValueError(f"Unknown RoPE type {rope}")
    # For one modality the SDK writes image_full_rope or video_full_rope,
    # while its ONNX reader searches for final_full_rope. Alias the same tensors.
    with ExitStack() as cleanup:
        if rope != "MULTI_ROPE":
            from generate_qwen3vl_rope_embeddings import (
                ChatTemplateParams, CONTEXT_LEN, DEFAULT_SYS_PROMPT_SIZE, GENERATION_PROMPT_SIZE,
                MODEL_NAME, RopeFileHander, RopeOption,
            )
            if list(out.glob("*final_full_rope_*.pt")):
                raise ValueError("Existing final RoPE tables found. Choose a separate output directory.")
            writer = RopeFileHander(MODEL_NAME, out)
            chat = ChatTemplateParams(CONTEXT_LEN, GENERATION_PROMPT_SIZE, DEFAULT_SYS_PROMPT_SIZE)
            pair = writer.get_cos_sin_file_path(chat, rope, RopeOption.FULL_ROPE, read=True)
            for kind, source in zip(("cos", "sin"), pair):
                alias = out / f"final_full_rope_{kind}.pt"
                alias.symlink_to(source.name)
                cleanup.callback(alias.unlink, missing_ok=True)
        extra = create_model(None, str(model), str(out), "fp32", "cpu", str(out / "cache_dir"),
                             vl_rope_type=rope, hf_token="false")
    fields = ("k_proj", "q_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    weights = {name: {"INT4": list(range(count))} for name in fields}
    weights["lm_head"] = {"INT4": [count]}
    run = dict(model_repo=str(model), original_model_repo=str(model), onnx_model_repo=str(out),
               out=str(out / "kinara_llm"), vision_out=str(out / "kinara_llm" / "vision"),
               prmpt_prc_sizes=[128], prmpt_context_size=4096, tkn_gen_sizes=[1024, 2048, 3072, 4096],
               weight_config=weights, specd_size=config.get("specd_size", 1), num_mcs_shards=1,
               tie_word_embeddings=hf["tie_word_embeddings"], use_8bit_prompt=config.get("use_8bit_prompt", False),
               attention_scale_layers=[], qxk_out_scale_32_layers=[])
    run.update(extra)
    if config.get("license_key"):
        run["license_key"] = config["license_key"]
    if not (out / "model.onnx").is_file():
        raise FileNotFoundError(out / "model.onnx")
    target = out / "kinara_run_config.yaml"
    target.write_text(yaml.safe_dump(run, sort_keys=False))
    print(f"Saved {target}", flush=True)


def load_split_onnx(run, vision_depth):
    import numpy as np
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(Path(run["onnx_model_repo"]) / "model.onnx"))
    weights = {tensor.name: tensor for tensor in model.graph.initializer}
    norms = (f"visual.blocks.{i}.norm{n}" for i in range(vision_depth) for n in (1, 2))
    missing = [name for name in norms if name + ".bias" not in weights]
    if not missing:
        return model

    # Older mode-1 exports omitted these affine offsets. Recover only missing
    # biases, using the configured source checkpoint and matching scale vectors.
    from safetensors import safe_open

    repo = Path(run["model_repo"])
    index = repo / "model.safetensors.index.json"
    shards = json.loads(index.read_text())["weight_map"] if index.is_file() else None
    with ExitStack() as stack:
        opened = {}

        def read(key):
            filename = shards[key] if shards is not None else "model.safetensors"
            if filename not in opened:
                opened[filename] = stack.enter_context(safe_open(repo / filename, framework="pt", device="cpu"))
            return opened[filename].get_tensor(key).float().numpy()

        for name in missing:
            scale = numpy_helper.to_array(weights[name + ".weight"])
            if not np.array_equal(scale, read(f"model.{name}.weight")):
                raise ValueError(f"Checkpoint {repo} and ONNX disagree on {name}.weight; regenerate mode 1")
            bias = read(f"model.{name}.bias")
            if bias.shape != scale.shape:
                raise ValueError(f"{name}.bias shape {bias.shape} differs from scale {scale.shape}")
            model.graph.initializer.append(numpy_helper.from_array(bias, name + ".bias"))
    print(f"Recovered {len(missing)} vision LayerNorm biases for legacy ONNX from {repo}", flush=True)
    return model


def generate_splits(run, vision_only=False):
    from caffe_loader import CaffeLoader

    loader = CaffeLoader(str(UTILS.parents[1]))
    from qwen3_vl.vl_model import Qwen3VLModel

    hf = checkpoint(Path(run["model_repo"]))
    dirs = {"llm": str(Path(run["out"]) / "llm"), "vision": run["vision_out"]}
    model = Qwen3VLModel(run, hf, loader.get_proto_utils(),
                         load_split_onnx(run, hf["vision_config"]["depth"]),
                         loader.get_caffe(), dirs, sdk=False)
    # The native SDK format exposes the network, scale and input paths per split.
    branch = model.vision_model if vision_only else model
    branch.dump_assets()
    branch.convert_model()
    if not vision_only:
        from qwen3_vl_caffe_splits import generate_fp32_splits
        generate_fp32_splits(run)



def load_run_config(path):
    run = yaml.safe_load(path.read_text())
    for key in ("model_repo", "onnx_model_repo", "out", "vision_out"):
        run[key] = str((path.parent / Path(run[key]).expanduser()).resolve())
    return run


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate Qwen3-VL-4B native split configurations")
    parser.add_argument("config", type=Path)
    parser.add_argument("--vision-only", action="store_true")
    parser.add_argument("--refresh-fp32-splits", action="store_true")
    args = parser.parse_args()
    run = load_run_config(args.config)
    if args.refresh_fp32_splits:
        from qwen3_vl_caffe_splits import generate_fp32_splits
        generate_fp32_splits(run)
    else:
        generate_splits(run, args.vision_only)
