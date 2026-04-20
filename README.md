# pipely

Reusable fine-tuning pipeline framework. One YAML, one `main.py`, four stages:

```
fetch(cfg.fetch)          # clone / copy raw data
prepare_data(cfg.prepare) # build CPT + SFT JSONL
train(cfg.train)          # LoRA fine-tune (Unsloth / MLX / HF)
export(cfg.export)        # GGUF + Ollama modelfile
```

## Install

```bash
pip install "pipely @ git+https://github.com/srajagop/pipely.git"
# optional extras (pick the one for your backend)
pip install "pipely[cuda] @ git+https://github.com/srajagop/pipely.git"
```

MLX on Mac and Unsloth on Windows/Linux-CUDA are installed separately in the
downstream project — pipely only shells out to them.

## Usage

From Python:

```python
from pathlib import Path
from pipely import load_config, fetch, prepare_data, train, export

cfg = load_config(Path("pipeline.yaml"))
fetch(cfg.fetch)
prepare_data(cfg.prepare, mode="cpt")
prepare_data(cfg.prepare, mode="sft")
train(cfg.train)
export(cfg.export)
```

Or from the CLI:

```bash
pipely pipeline.yaml                    # run all stages
pipely pipeline.yaml --stage fetch      # run a single stage
pipely pipeline.yaml --stage prepare    # runs cpt + sft (whichever are configured)
pipely pipeline.yaml --stage train --dry-run
```

## Pipeline YAML shape

```yaml
workspace: .

project:
  name: songllama

fetch:
  raw_dir: data/raw
  sources:
    - { type: copy_file, source: songs_db.csv, dest: songs_db.csv }
    # - { type: github, repo: org/repo, depth: 1 }
    # - { type: files,  source: /some/path, pattern: "**/*.md" }

prepare:
  processed_dir: data/processed
  sft:
    source: { type: csv, path: data/raw/songs_db.csv }
    template:
      system: "..."
      user: "Song: {title}..."
      assistant: "{emotion}"
    train_ratio: 0.9
    seed: 42

train:
  backend: unsloth            # unsloth | mlx | hf
  model: { name: unsloth/gemma-3-4b-it, max_seq_length: 2048 }
  lora:  { r: 16, alpha: 16, dropout: 0 }
  phases:
    - { name: sft, data: data/processed/songs_sft_train.jsonl,
        epochs: 3, learning_rate: 2.0e-4, batch_size: 2, grad_accum_steps: 4,
        weight_decay: 0.095,
        warmdown: { type: linear, final_fraction: 0.72 },
        ema:      { decay: 0.9965 } }
  seeds: [42]
  output_dir: output/checkpoints
  record_dir: records

export:
  formats: [gguf]
  quantization: q4_K_M
  ollama: { model_name: songllama-emotions }
```
