# Quantizing Llama-3.2-3B-Instruct

This example shows how to quantize Llama-3.2-3B Efficient Quantization-Aware Training (eQAT).

### Quantization Flow : EQAT

```bash
python3 -m GenAIQuant --config ./configs/eqat.yaml --model meta-llama/Llama-3.2-3B-Instruct
```

**If quantization is already complete and you have weights stored in `./output/eqat/meta-llama_Llama-3.2-3B-Instruct/`, skip quantization and run evaluation only:**

```bash
python3 -m GenAIQuant --config ./configs/eqat.yaml --model meta-llama/Llama-3.2-3B-Instruct --skip-quantization
```

Output will be stored in `./output/eqat/meta-llama_Llama-3.2-3B-Instruct/`

The output folder will contain the following subfolders

```
output/eqat/meta-llama_Llama-3.2-3B-Instruct/
├── dequant/              # Contains dequantized model weights in safetensor format
                            along with model configs and processor files
└── dequant_eval
    ├── lm_eval.json      # Evaluation results on LM tasks
```

### Expected Scores

| Quantization Flow                | MMLU  | Arc Challenge | Arc Easy | boolq | hellaswag | openbookqa | piqa  | WinoGrande | gsm8k |
| -------------------------------- | ----- | ------------- | -------- | ----- | --------- | ---------- | ----- | ---------- | ----- |
| **Float Model (Baseline)** | 59.58 | 43.34         | 73.91    | 78.47 | 52.21     | 27.6       | 76.01 | 67.25      | 64.75 |
| **EQAT**                   | 57.98 | 43.43         | 73.99    | 76.51 | 51.64     | 26.4       | 74.37 | 66.85      | 61.78 |

_Note: Higher scores are better for all metrics._