# Quantizing Qwen3-VL-4B-Instruct

This example shows how to quantize the Qwen3-VL-4B-Instruct vision-language model (VLM) using QuaRot with GPTQ.

> **Note:** Qwen3-VL support was added together with the transformers 4.57.1 upgrade. The model
> wiring, QDQ hooks, and the QuaRot rotation/fusion meta
> ([`metas/qwen3_vl.py`](../../GenAIQuant/model_preparer/metas/qwen3_vl.py)) have been validated
> against a Qwen3-VL checkpoint. Update the `--model` id below to match the exact checkpoint you
> are using.

### Quantization Flow: QuaRot + GPTQ

```bash
python3 -m GenAIQuant --config configs/quarot_gptq.yaml --model Qwen/Qwen3-VL-4B-Instruct
```

**If quantization is already complete and you have weights stored in `./output/quarot_gptq/Qwen_Qwen3-VL-4B-Instruct/`, skip quantization and run evaluation only:**

```bash
python3 -m GenAIQuant --config configs/quarot_gptq.yaml --model Qwen/Qwen3-VL-4B-Instruct --skip-quantization
```

Output will be stored in `./output/quarot_gptq/Qwen_Qwen3-VL-4B-Instruct/`

The output folder will contain the following subfolders

```
output/quarot_gptq/Qwen_Qwen3-VL-4B-Instruct/
├── dequant/              # Contains dequantized model weights in safetensor format
                            along with model configs and processor files
├── dequant_eval
|   └──vlm_eval.json     # Evaluation results on VLM tasks
```

This runs the full quantization workflow according to the provided configuration.

### Sanity check

[`configs/sanity_check.yaml`](configs/sanity_check.yaml) is a fast, human-eyeballed smoke test
(no pass/fail metric). It runs a handful of built-in text and image prompts through the quantized
model and writes the sample responses to `sanity_check.json` so you can confirm the model still
answers coherently. Because Qwen3-VL is thinking-capable, `enable_thinking: true` splits each
output into separate `THINKING` / `RESPONSE` blocks (set it to `false` for raw output). Point
`sanity_check_image` at a local file if the host cannot reach the default demo image URL.

Run it with:

```bash
python3 -m GenAIQuant --config configs/sanity_check.yaml --model Qwen/Qwen3-VL-4B-Instruct
```
