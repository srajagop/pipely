"""Smoke tests that exercise the CPU-only stages (fetch + prepare)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from pipely import Pipeline, fetch, load_config, prepare_data


@pytest.fixture()
def tiny_csv(tmp_path: Path) -> Path:
    p = tmp_path / "songs.csv"
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["title", "artist", "movie", "language", "emotion"])
        w.writerow(["A", "X", "M1", "Telugu", "Joy"])
        w.writerow(["B", "Y", "M2", "Tamil", "Sadness"])
        w.writerow(["C", "Z", "M3", "Hindi", "Love"])
        w.writerow(["D", "X", "M4", "Telugu", "Joy"])
    return p


def test_fetch_copies_csv(tmp_path: Path, tiny_csv: Path) -> None:
    fetch({
        "_workspace": tmp_path,
        "raw_dir": "data/raw",
        "sources": [
            {"type": "copy_file", "source": str(tiny_csv), "dest": "songs.csv", "overwrite": True},
        ],
    })
    assert (tmp_path / "data/raw/songs.csv").is_file()


def test_prepare_sft_from_csv(tmp_path: Path, tiny_csv: Path) -> None:
    (tmp_path / "data/raw").mkdir(parents=True)
    (tmp_path / "data/raw/songs.csv").write_bytes(tiny_csv.read_bytes())

    prepare_data({
        "_workspace": tmp_path,
        "processed_dir": "data/processed",
        "sft": {
            "source": {"type": "csv", "path": "data/raw/songs.csv"},
            "template": {
                "system": "classify",
                "user": "{title} by {artist}",
                "assistant": "{emotion}",
            },
            "train_ratio": 0.75,
            "seed": 42,
        },
    })

    train_path = tmp_path / "data/processed/dataset_sft_train.jsonl"
    val_path = tmp_path / "data/processed/dataset_sft_val.jsonl"
    assert train_path.is_file() and val_path.is_file()

    train_rows = [json.loads(ln) for ln in train_path.read_text().splitlines()]
    val_rows = [json.loads(ln) for ln in val_path.read_text().splitlines()]
    assert len(train_rows) + len(val_rows) == 4
    assert len(train_rows) == 3 and len(val_rows) == 1

    first = train_rows[0]
    assert set(first.keys()) == {"conversations"}
    roles = [m["role"] for m in first["conversations"]]
    assert roles == ["system", "user", "assistant"]


def test_prepare_sft_from_jsonl(tmp_path: Path) -> None:
    """JSONL source type loads pre-existing ShareGPT rows as-is."""
    (tmp_path / "data/raw").mkdir(parents=True)
    jsonl_path = tmp_path / "data/raw/handwritten.jsonl"
    rows = [
        {"conversations": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "What is X?"},
            {"role": "assistant", "content": "X is Y."},
        ]},
        {"conversations": [
            {"role": "user", "content": "Explain Z."},
            {"role": "assistant", "content": "Z means W."},
        ]},
    ]
    jsonl_path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    prepare_data({
        "_workspace": tmp_path,
        "processed_dir": "data/processed",
        "sft": {
            "sources": [{"type": "jsonl", "path": "data/raw/handwritten.jsonl"}],
            "train_ratio": 0.5,
            "seed": 42,
        },
    })

    train_path = tmp_path / "data/processed/dataset_sft_train.jsonl"
    val_path = tmp_path / "data/processed/dataset_sft_val.jsonl"
    assert train_path.is_file() and val_path.is_file()
    train_rows = [json.loads(ln) for ln in train_path.read_text().splitlines()]
    val_rows = [json.loads(ln) for ln in val_path.read_text().splitlines()]
    assert len(train_rows) + len(val_rows) == 2


def test_prepare_sft_mixed_sources(tmp_path: Path, tiny_csv: Path) -> None:
    """Multiple sources (csv + jsonl) get merged before splitting."""
    (tmp_path / "data/raw").mkdir(parents=True)
    (tmp_path / "data/raw/songs.csv").write_bytes(tiny_csv.read_bytes())

    jsonl_path = tmp_path / "data/raw/extra.jsonl"
    extra = {"conversations": [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": "A"},
    ]}
    jsonl_path.write_text(json.dumps(extra), encoding="utf-8")

    prepare_data({
        "_workspace": tmp_path,
        "processed_dir": "data/processed",
        "sft": {
            "sources": [
                {
                    "type": "csv",
                    "path": "data/raw/songs.csv",
                    "template": {
                        "system": "classify",
                        "user": "{title} by {artist}",
                        "assistant": "{emotion}",
                    },
                },
                {"type": "jsonl", "path": "data/raw/extra.jsonl"},
            ],
            "train_ratio": 0.8,
            "seed": 42,
        },
    })

    train_path = tmp_path / "data/processed/dataset_sft_train.jsonl"
    val_path = tmp_path / "data/processed/dataset_sft_val.jsonl"
    train_rows = [json.loads(ln) for ln in train_path.read_text().splitlines()]
    val_rows = [json.loads(ln) for ln in val_path.read_text().splitlines()]
    assert len(train_rows) + len(val_rows) == 5  # 4 csv + 1 jsonl


def test_pipeline_end_to_end_config(tmp_path: Path, tiny_csv: Path) -> None:
    (tmp_path / "songs.csv").write_bytes(tiny_csv.read_bytes())
    yaml_path = tmp_path / "pipeline.yaml"
    yaml_path.write_text(
        """\
workspace: .
fetch:
  raw_dir: data/raw
  sources:
    - { type: copy_file, source: songs.csv, dest: songs.csv, overwrite: true }
prepare:
  processed_dir: data/processed
  sft:
    source: { type: csv, path: data/raw/songs.csv }
    template:
      system: s
      user: "{title}"
      assistant: "{emotion}"
    train_ratio: 0.75
    seed: 42
""",
        encoding="utf-8",
    )
    cfg = load_config(yaml_path)
    pipe = Pipeline(cfg)
    pipe.fetch()
    pipe.prepare_data("sft")
    assert (tmp_path / "data/processed/dataset_sft_train.jsonl").is_file()
