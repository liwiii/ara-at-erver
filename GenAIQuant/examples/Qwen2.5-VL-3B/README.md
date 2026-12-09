# Quantizing Qwen2.5-VL-3B-Instruct

This example shows how to quantize the Qwen2.5-VL-3B-Instruct vision-language model (VLM) using QuaRot, Efficient Quantization-Aware Training (eQAT) with Modality Balanced Quantization (MBQ).

### Quantization Flow: QuaRot + EQAT w/ MBQ

```bash
python3 -m GenAIQuant --config configs/quarot_mbq.yaml --model Qwen/Qwen2.5-VL-3B-Instruct
```

**If quantization is already complete and you have weights stored in `./output/quarot_mbq/Qwen_Qwen2.5-VL-3B-Instruct/`, skip quantization and run evaluation only:**

```bash
python3 -m GenAIQuant --config configs/quarot_mbq.yaml --model Qwen/Qwen2.5-VL-3B-Instruct --skip-quantization
```

Output will be stored in `./output/quarot_mbq/Qwen_Qwen2.5-VL-3B-Instruct/`

The output folder will contain the following subfolders

```
output/quarot_mbq/Qwen_Qwen2.5-VL-3B-Instruct/
├── dequant/              # Containes dequantized model weights in safetensor format
                            along with model configs and processor files
├── dequant_eval
|   └──vlm_eval.json     # Evaluation results on VLM tasks
```


This runs the full quantization workflow according to the provided configuration.