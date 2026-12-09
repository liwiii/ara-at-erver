import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper

from vision_eval_common import HEADS, HERE, ONNX, pixels, samples


def session(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 12
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def layer_probe(feeds, original_heads, dest):
    model = onnx.load(ONNX, load_external_data=False)
    layers = {"patch": "Cast_5", "position": "Cast_22", "patch_plus_pos": "Cast_25",
              "norm1": "Cast_28", "attn_residual": "Cast_69", "norm2": "Cast_72"}
    nodes = list(model.graph.node)
    for i in range(24):
        key = f"model.visual.blocks.{i}.mlp.linear_fc2.bias"
        idx = next(k for k, n in enumerate(nodes) if key in n.input)
        tail = nodes[idx+1:idx+6]
        assert [n.op_type for n in tail] == ["Cast", "Cast", "Add", "Cast", "Cast"]
        layers[f"block_{i}"] = tail[-1].output[0]
    for node in layers.values():
        model.graph.output.append(helper.make_tensor_value_info(node, TensorProto.FLOAT, ["patches", 1024]))
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        graph = Path(tmp) / "probe.onnx"
        (graph.parent / "weights.bin").symlink_to(ONNX.parent / "weights.bin")
        onnx.save(model, graph)
        outputs = session(graph).run([*layers.values(), *HEADS], feeds)
    probes = dict(zip(layers, outputs[:len(layers)], strict=True))
    delta = np.max(np.abs(probes.pop("position") - np.load(HERE / "feeds/position.npy")))
    from vision_eval_common import save_json
    endpoint_delta = {n: float(np.abs(a - original_heads[n]).max())
                      for n, a in zip(HEADS, outputs[len(layers):], strict=True)}
    save_json("probe_checks.json", dict(position_max_abs=float(delta), endpoint_max_abs=endpoint_delta))
    assert all(a.shape == (576, 1024) and np.isfinite(a).all() for a in probes.values())
    np.savez(dest / "first_image_layers.npz", **probes)


def main():
    dest = HERE / "onnx"
    dest.mkdir(exist_ok=True)
    with np.load(HERE / "feeds/geometry.npz") as geo:
        feeds = dict(geo)
    test = samples()
    net = session(ONNX)
    assert set(x.name for x in net.get_outputs()) == set(HEADS)
    for row in test:
        start = time.monotonic()
        feeds["pixel_values"] = pixels(row)
        values = dict(zip(HEADS, net.run(list(HEADS), feeds), strict=True))
        assert all(x.shape == (144, 2560) and np.isfinite(x).all() for x in values.values())
        np.savez(dest / (row["id"] + ".npz"), **values)
        print(row["id"], f"{time.monotonic() - start:.2f}s", flush=True)
    del net
    first = test[0]
    feeds["pixel_values"] = pixels(first)
    with np.load(dest / (first["id"] + ".npz")) as original:
        layer_probe(feeds, original, dest)


if __name__ == "__main__":
    main()
