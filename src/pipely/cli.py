"""`pipely` CLI entry point."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from pipely.config import load_config
from pipely.pipeline import Pipeline

STAGES = ("fetch", "prepare", "train", "export", "all")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pipely",
        description="Run a fine-tuning pipeline (fetch -> prepare -> train -> export).",
    )
    parser.add_argument("config", type=Path, nargs="?", default=Path("pipeline.yaml"))
    parser.add_argument("--stage", choices=STAGES, default="all")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume training from the latest checkpoint-<step>/ under the phase output dir",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    try:
        cfg = load_config(args.config)
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    pipe = Pipeline(cfg, dry_run=args.dry_run, resume=args.resume)
    try:
        if args.stage == "all":
            pipe.run_all()
        else:
            pipe.run_stage(args.stage)
    except Exception as e:  # noqa: BLE001 -- surface any stage failure to the CLI
        print(f"stage {args.stage} failed: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
