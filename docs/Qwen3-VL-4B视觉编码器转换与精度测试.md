# Qwen3-VL-4B 视觉编码器转换与精度测试

在 `xai_server` 上，将 Qwen3-VL-4B-Instruct 的 SDK ONNX 转为 Ara240 的 Caffe 视觉分片，再用 ONNX Runtime 和 Caffe CPU 对比视觉特征。

## 运行

```bash
cd ~/my-ara-proj
source ~/venv/nxp/bin/activate

# 从现有 SDK ONNX 生成一份单独的 Caffe 分片
python convert_vision.py --vision-dir ./vision_build

# 用刚生成的分片做精度对比
python check_vision_accuracy.py --vision-dir ./vision_build
```

转换读取 `qwen3_vl_4b_out/kinara_run_config.yaml`，生成的网络和权重位于 `vision_build/vision/default_split/`。如需从原始检查点重新导出 SDK ONNX，先运行 `./llm_model_gen_v2 --mode 1 --config qwen3_vl_4b.yaml`。

只复测项目当前的正式分片，可直接运行 `python check_vision_accuracy.py`。转换命令省略 `--vision-dir` 时，会重写配置中 `vision_out` 指向的正式视觉分片。

## 查看结果

脚本读取 MM-Vet test 前 10 条记录（7 张不同图片），等比缩放、居中补黑至 384×384。两端使用同一份像素张量。对照模型是 `whyu_mm-vet/onnx_compare/vision/vision.onnx`，由 [export_mmvet_onnx.py](export_mmvet_onnx.py) 生成。

每次测试都会打印结果目录 `whyu_mm-vet/caffe_compare/runs/<本次运行>/`。打开其中的 `comparison.json`，看 `all_rows` 中的最终视觉特征 `image_embeds` 和三个 `deepstack_*` 输出。`cosine` 越接近 1 越好，`rel_l2` 是误差范数除以 ONNX 输出范数，越小越好。逐样本结果在 `per_sample`。

修正转换后的参考值为 `image_embeds.cosine ≈ 0.998994`、`rel_l2 ≈ 4.49%`。[查看参考报告](whyu_mm-vet/caffe_compare/after_conversion/comparison.json)

## 根目录脚本

| 用途 | 文件 |
|---|---|
| 视觉转换入口与 SDK 适配实现 | [convert_vision.py](convert_vision.py)、[qwen3_vl_conversion.py](qwen3_vl_conversion.py) |
| 精度测试入口 | [check_vision_accuracy.py](check_vision_accuracy.py) |
| 准备图片与输入张量 | [prepare_vision_inputs.py](prepare_vision_inputs.py) |
| 两端推理 | [run_vision_onnx.py](run_vision_onnx.py)、[run_vision_caffe.py](run_vision_caffe.py) |
| 汇总输出误差 | [compare_vision_outputs.py](compare_vision_outputs.py) |
