# Quantizing Llama-3.1-8B-Instruct

This example shows how to quantize Llama-3.1-8B Efficient Quantization-Aware Training (eQAT).

### Quantization Flow : EQAT

```bash
python3 -m GenAIQuant --config ./configs/eqat.yaml --model meta-llama/Llama-3.1-8B-Instruct
```

**If quantization is already complete and you have weights stored in `./output/eqat/meta-llama_Llama-3.1-8B-Instruct/`, skip quantization and run evaluation only:**

```bash
python3 -m GenAIQuant --config ./configs/eqat.yaml --model meta-llama/Llama-3.1-8B-Instruct --skip-quantization
```

Output will be stored in `./output/eqat/meta-llama_Llama-3.1-8B-Instruct/`

The output folder will contain the following subfolders

```
output/eqat/meta-llama_Llama-3.1-8B-Instruct/
├── dequant/              # Contains dequantized model weights in safetensor format
                            along with model configs and processor files
└── dequant_eval
    ├── lm_eval.json      # Evaluation results on LM tasks
```

### Expected Scores

| Quantization Flow                | MMLU  | Arc Challenge | Arc Easy | boolq | hellaswag | openbookqa | piqa  | WinoGrande | gsm8k |
| -------------------------------- | ----- | ------------- | -------- | ----- | --------- | ---------- | ----- | ---------- | ----- |
| **Float Model (Baseline)** | 68.1  | 51.9          | 81.7     | 84.1  | 59.1      | 33.4       | 80.0  | 73.9       | 75.7  |
| **EQAT**                   | 67.11 | 51.11         | 81.61    | 84.01 | 58.17     | 32.0       | 79.71 | 73.4       | 70.96 |

_Note: Higher scores are better for all metrics._
