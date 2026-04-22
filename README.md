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
pipely pipeline.yaml --stage train --resume   # resume from last checkpoint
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

  # CPT — continued pre-training (raw text)
  cpt:
    sources:
      - type: files
        path: data/raw/code
        extensions: [.brs, .xml]
      - type: jsonl                     # pre-built {"text": "..."} rows
        path: data/raw/extra_corpus.jsonl
    output: dataset_cpt.jsonl
    min_chars: 50
    lang_by_ext:
      .brs: brightscript
      .xml: xml

  # SFT — supervised fine-tuning (conversation pairs)
  sft:
    sources:
      - type: csv
        path: data/raw/songs_db.csv
        template:
          system: "You classify songs by emotion."
          user: "Song: {title}\nArtist: {artist}"
          assistant: "{emotion}"
      - type: jsonl                     # handwritten ShareGPT pairs
        path: data/raw/handwritten_sft.jsonl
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

## Prepare stage — data source types

The prepare stage supports **multiple sources** that get merged before the train/val split.
Both CPT and SFT accept a `sources:` list (plural). The singular `source:` key also works for
backward compatibility.

### SFT source types

| Type | Input | Output |
|------|-------|--------|
| `csv` | CSV file + user/assistant templates with `{column}` placeholders | ShareGPT conversation rows |
| `files` | Directory of files + templates with `{name}`, `{path}`, `{content}` placeholders | ShareGPT conversation rows |
| `jsonl` | Pre-existing JSONL with `{"conversations": [...]}` rows | Passed through as-is |

The `jsonl` type is how you supply **handwritten SFT pairs** — the equivalent of
localllama's `generate_handwritten_sft_pairs()` pattern. Write one ShareGPT row per line:

```json
{"conversations": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```

### CPT source types

| Type | Input | Output |
|------|-------|--------|
| `files` | Directory of code/text files | `{"text": "..."}` rows with code fences |
| `jsonl` | Pre-existing JSONL with `{"text": "..."}` rows | Passed through as-is |

### Mixing sources

You can combine multiple source types. All rows are merged, then split into train/val:

```yaml
sft:
  sources:
    - type: csv                         # 100 rows from CSV template
      path: data/raw/songs.csv
      template: { ... }
    - type: jsonl                       # 20 handwritten expert pairs
      path: data/raw/handwritten.jsonl
    - type: jsonl                       # 50 rows from an external tool
      path: data/raw/generated.jsonl
  train_ratio: 0.9
```

## Project structure

```
pipely/
  pyproject.toml
  src/pipely/
    config.py           load_config(yaml) -> Config
    pipeline.py         Pipeline(cfg) wrapper
    cli.py              `pipely pipeline.yaml --stage ...`
    fetch/              github clone, copy_file, copy_tree, extract_code
    prepare/            csv/files/jsonl -> CPT/SFT JSONL
    train/              pluggable backends
      checkpoint.py     find_last_checkpoint (resume)
      schedule.py       linear LR warmdown (parameter-golf)
      ema.py            weight EMA (parameter-golf)
      unsloth_backend.py
      mlx_backend.py
      hf_backend.py
    export/             GGUF + Ollama (auto-clones llama.cpp)
    records/            dated experiment records
  tests/test_smoke.py   CPU-only regression tests
```

## Tests

```bash
python -m pytest pipely/tests -v
```
