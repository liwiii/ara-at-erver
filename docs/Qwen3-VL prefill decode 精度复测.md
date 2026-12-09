# Qwen3-VL prefill / decode 精度复测

在 `xai_server` 上执行，脚本都在项目根目录。基准是 ONNX Runtime CPU，对比端是 SDK Caffe CPU（FP32，`qdq=0`）。默认取 MM-Vet 前 10 条，每条自由生成 10 个 token。

```bash
cd ~/my-ara-proj
source ~/venv/nxp/bin/activate
```

## 只复测语言模型

复用上次的 384×384 图片和视觉特征。ONNX 和 Caffe 分别读取本端的特征，重新计算 prefill、decode 和 KV cache。

```bash
baseline=whyu_mm-vet/caffe_compare/vlm_split_fix_20261209_101219_2AZIGv
python check_vlm_accuracy.py --reuse-vision "$baseline"
```

在命令末尾加 `--samples 2` 可先跑 `v1_0` 和 `v1_1`。每次运行都会在 `whyu_mm-vet/caffe_compare/` 下新建一个 `vlm_prefill_decode_*` 目录，终端会打印路径。先看里面的 **`vlm_report.md`**，其中列出了每条样本两端的 10 个 token ID、首个分歧位置和 logits 误差。

## 从图片重跑整条链路

```bash
python check_vlm_accuracy.py
```

脚本会把图片等比缩放并补黑至 384×384，再分别运行两个视觉编码器和语言模型。未设置 `ARA_VISION_DIR` 时，默认使用已验证的 Caffe 视觉产物 `whyu_mm-vet/caffe_compare/202612090931`。更换视觉模型时，用 `--vision-dir 目录` 指定包含 `assets/` 和 `vision/default_split/` 的目录。

## 单独运行某个阶段

把 `run_dir` 设为本次运行打印的目录。以下命令可在同一目录中依次重算对应结果。Caffe 的自由生成走自己的 token 和 KV，同前缀对比另外使用 ONNX 选出的 token。

```bash
run_dir="whyu_mm-vet/caffe_compare/本次复测目录"
python run_vlm_onnx.py "$run_dir"
python run_vlm_caffe.py "$run_dir"
python compare_vlm_prefill_decode.py "$run_dir"
python check_vlm_decode_with_onnx_kv.py "$run_dir"
python compare_vlm_prefill_decode.py "$run_dir" --summary
```

| 脚本 | 计算内容 | 主要输出 |
|---|---|---|
| [run_vlm_onnx.py](../run_vlm_onnx.py) | 整段 prefill，再逐 token decode；每步使用上一步返回的 KV | `onnx_language/`、`onnx_kv/` |
| [run_vlm_caffe.py](../run_vlm_caffe.py) | 按 128-token 分块 prefill，使用绝对位置 causal mask；decode 按位置回写当前 V | `caffe_language/` |
| [compare_vlm_prefill_decode.py](../compare_vlm_prefill_decode.py) | 比较 prefill 末位和 decode 的全词表 logits，同时核对自由生成 token | `vlm_comparison.json`、`vlm_report.md` |
| [check_vlm_decode_with_onnx_kv.py](../check_vlm_decode_with_onnx_kv.py) | 每一步都换入 ONNX 历史 KV 和当前输入 token，单独测一次 Caffe decode | `decode_onnx_kv_comparison.json` |

**计数口径**　生成的第 1 个 token 来自 prefill，第 2–10 个来自前 9 次 decode。脚本再执行第 10 次 decode 测量下一位置的 logits，因此每端保存 11 行 logits，报告只列 10 个生成 token。固定长度复测遇到 EOS 也会继续。

**上次完整结果**　prefill 首 token 一致 10/10，自由生成一致 98/100。两个差异位置在 ONNX 中均有两个 token 并列最高。[逐样本报告](../whyu_mm-vet/caffe_compare/vlm_split_fix_20261209_101219_2AZIGv/vlm_report.md)

FP32 语言分片需要重新生成时，参见[分片转换与边界检查说明](vlm_prefill_decode_accuracy.md)。
