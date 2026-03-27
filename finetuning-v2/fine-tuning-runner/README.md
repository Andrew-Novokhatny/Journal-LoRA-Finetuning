# Fine-Tuning Runner

This directory contains helper scripts for pilot and full LoRA runs.

## Gemma Pilot Run
```bash
./finetuning-v2/fine-tuning-runner/run_gemma_lora.sh pilot
```

## Gemma Full Run
```bash
./finetuning-v2/fine-tuning-runner/run_gemma_lora.sh full
```

## Llama Pilot Run
```bash
./finetuning-v2/fine-tuning-runner/run_llama_lora.sh pilot
```

## Llama Full Run
```bash
./finetuning-v2/fine-tuning-runner/run_llama_lora.sh full
```

## Overrides
You can override defaults via env vars:
- `MODEL_DIR` (default: `finetuning-v2/models/gemma`)
- `DATA_DIR` (default: `finetuning-v2/data/training_data`)
- `ADAPTER_DIR` (default: `finetuning-v2/models/gemma/adapter_checkpoints`)
- `PILOT_ADAPTER`, `FULL_ADAPTER`
- `PILOT_ITERS`, `EPOCHS`, `FULL_ITERS`, `SAVE_EVERY`
- `CONFIG_PATH` (default: model directory `lora_config.yaml`)
- `EXTRA_ARGS` (pass-through CLI flags to `mlx_lm lora`)

LoRA hyperparameters (rank/alpha/dropout/etc.) are read from the model-specific
`lora_config.yaml` files.
