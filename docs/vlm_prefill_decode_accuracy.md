# VLM prefill 与 decode 精度验证

日常复测命令和脚本入口见[复测 README](README.md)。

在服务器项目根目录激活 `nxp` 环境后运行下列命令。`--vision-dir` 指向 Caffe 视觉分片的上层目录，其中包含 `assets/` 和 `vision/default_split/`。

```bash
cd ~/my-ara-proj
source ~/venv/nxp/bin/activate
python llm_model_gen_v2 --mode 3 --config qwen3_vl_4b_out/kinara_run_config.yaml --refresh-fp32-splits
python check_vlm_accuracy.py --vision-dir whyu_mm-vet/caffe_compare/202612090931
```

完整转换（模式 2、3）会自动生成 FP32 Caffe 分片。上面的第一条 Python 命令适用于已有 ONNX 转换产物和分片权重的情况，只更新语言分片图与 FP32 配置。每个语言分片的 `config_caffe_fp32.yaml` 指向 `split_<层号>.fp32.prototxt` 和共享权重；SDK 的 `config_ara2.yaml` 用于编译 DVM。LM head 继续使用同一份图和权重。

Prefill 调用方传入形状为 `[块长度, 上下文容量]` 的加性 mask。块起点为 `start` 时，有效行 `j` 可以访问位置 0 到 `start+j`，补齐行的可见范围截止到最后一个有效 key。Caffe 图内执行加法和 softmax。Decode 分片输出当前 token 的 V 投影；调用方将其写入绝对位置，并按通道更新该 64-token 组的指数，随后运行使用新 K/V 的注意力。

每次运行创建独立的 `whyu_mm-vet/caffe_compare/vlm_prefill_decode_<时间>_<编号>/`。测试复用 MM-Vet 前 10 条问题，将图片等比缩放、补黑至 384×384，分别运行 ONNX 和 Caffe 的视觉编码器。两端共用 prompt、token ID 和位置编码，各自使用本端的最终视觉特征、三路 DeepStack 特征和 36 层语言模型。ONNX Runtime CPU 为基准，Caffe CPU 使用 FP32 分片和 `qdq=0`。

| 结果文件 | 如何解读 |
|---|---|
| `vlm_report.md` | 汇总数值、逐样本两端的 10 个自由生成 token ID 及首个分歧位置。 |
| `split_boundaries.json` | 用真实分片核对跨块、补齐和末块的 mask，以及 cache 位置 62–65 的写入和指数更新。 |
| `vlm_comparison.json` | `summary.prefill` 比较最后一个有效 prompt 位置的全词表 logits。`decode_same_onnx_prefix` 每步都给 Caffe 喂入 ONNX 选出的 token，两端保留各自的 KV cache。`free_running` 比较各自贪心生成的 10 个 token。 |
| `decode_onnx_kv_comparison.json` | 逐步重新导入 ONNX 的全部 36 层历史 K/V 和相同输入 token，用于单独测量 Caffe 的一次 decode。 |
| `host_control_comparison.json` | 开启 `--host-control` 时，对首条样本单独验证跨块 causal softmax 和当前 V 的浮点回写。对照仅在主机端执行。 |
| `decode_v_write_control.json` | 开启 `--host-control` 时，对首条样本逐步导入 ONNX KV，仅改变当前 V 的回写方式。 |
| `prompts.json`、`vlm_settings.json`、`*.log` | 问题与 prompt 长度、输入摘要、模型位置和各阶段执行日志。 |
| `onnx_language/`、`caffe_language/`、`onnx_kv/` | 逐样本完整 logits、所选 token，以及可按前缀切片的 ONNX K/V。 |

生成序列固定记录 10 个 token。第 1 个来自 prefill，第 2–10 个来自前 9 次 decode；第 10 次 decode 也比较 logits，其预测仅作为诊断。首次 EOS 位置和自然停止时的文本分别记录在 `first_eos_position` 和 `text_before_eos`。

`cosine` 越接近 1 越好。`rel_l2` 为误差 L2 范数除以 ONNX 输出范数，越小越好。汇总前按位置拼接全词表 logits。`top1_equal` 为预测 token 相同的位置数。这些指标衡量两端数值一致性，MM-Vet 问答任务分数需要另行评测。
