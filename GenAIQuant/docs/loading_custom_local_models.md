# Loading Custom Local Models

GenAIQuant supports loading models directly from local file storage in addition to pulling them from the HuggingFace Hub. Pass a local directory path to `--model` instead of a HuggingFace model identifier:

```bash
python -m GenAIQuant --model <local-path-to-model> --config <path-to-config>
```

For example:

```bash
python -m GenAIQuant --model /path/to/my_local_model --config <SDK_ROOT_PATH>/GenAIQuant/configs/llama_3_2_3b/eqat.yaml
```

### Requirements

A local model can be loaded only when **both** of the following conditions are met:

#### 1. Model Architecture Is Supported

The architecture declared in the model's `config.json` must be one that GenAIQuant recognises and has a quantization flow for.

If the `model_type` value in `config.json` does not match a supported architecture, GenAIQuant will raise an error at load time.

#### 2. Model Is in HuggingFace Exported Format

The local directory must follow the standard HuggingFace `save_pretrained` layout. GenAIQuant uses the HuggingFace `transformers` library to load the model, so the directory is expected to contain:

| File / Pattern                                                          | Purpose                                           |
| ----------------------------------------------------------------------- | ------------------------------------------------- |
| `config.json`                                                         | Model architecture and hyperparameters (required) |
| `tokenizer.json` and/or `tokenizer_config.json`                     | Tokenizer definition (required for LLMs)          |
| `model.safetensors` **or** `model-NNNNN-of-NNNNN.safetensors` | Model weights in SafeTensors format (preferred)   |
| `pytorch_model.bin` **or** `pytorch_model-NNNNN-of-NNNNN.bin` | Model weights in legacy PyTorch format (fallback) |
| `generation_config.json`                                              | Generation defaults (optional but recommended)    |
| `preprocessor_config.json` / `processor_config.json`                | Required for vision-language models (VLMs)        |
| `special_tokens_map.json`                                             | Special token mappings (optional)                 |

A model saved with `model.save_pretrained("/path/to/my_local_model")` in `transformers` will automatically produce this layout.

> **Note:** SafeTensors format (`.safetensors`) is strongly preferred over legacy `.bin` files for faster loading and improved memory safety.