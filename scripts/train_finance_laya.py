"""Prepare or run a finance Laya Boolean fine-tune without touching test data.

Run this with the local Laya source on ``PYTHONPATH``.  It defaults to a dry
run.  The real training mode deliberately disables Laya's internal training
calibration slice: finance temperature and routing-threshold choices must be
made later from a separate validation set, never from train or test rows.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DEFAULT_BASE = Path(
    "/Users/surya/.cache/huggingface/hub/models--convaiinnovations--laya/"
    "snapshots/7b928d828b7b0e022f929d9bd2e44165aa270148"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=REPO_ROOT / "data" / "financial_phrasebank_75" / "laya_boolean_train.jsonl",
    )
    parser.add_argument(
        "--validation",
        type=Path,
        default=None,
        help="Separate Laya JSONL validation data; required for --run.",
    )
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "artifacts" / "finance_laya_qwen_correctness_v1",
        help="New output directory; never point this at --base or a teammate checkpoint.",
    )
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--micro-batch", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--run",
        action="store_true",
        help="Actually fine-tune. Without this flag the script only validates the data and budget.",
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.micro_batch < 1 or args.grad_accum < 1:
        parser.error("--epochs, --micro-batch, and --grad-accum must be positive")
    if args.run and args.validation is None:
        parser.error("--validation is required for --run so held-out validation is explicit")
    if args.run and args.out.resolve() == args.base.resolve():
        parser.error("--out must be a new directory, not the original --base checkpoint")
    if args.run and args.out.exists():
        parser.error(f"Refusing to overwrite existing output directory {args.out}")
    return args


def main() -> None:
    args = parse_args()
    try:
        from laya.train import TrainConfig, dry_run, finetune
    except ImportError as error:
        raise SystemExit(
            "Could not import local Laya. Run with the source on PYTHONPATH, for example: "
            "PYTHONPATH=/Users/surya/refs/laya python scripts/train_finance_laya.py"
        ) from error

    if args.run and args.device == "mps":
        import torch

        if not torch.backends.mps.is_available():
            raise SystemExit(
                "MPS is unavailable in this Python environment. Create or activate an "
                "MPS-compatible environment before --run, or explicitly choose --device cpu "
                "after approving its potentially long runtime."
            )

    if not args.data.is_file():
        raise SystemExit(f"Training data does not exist: {args.data}")
    if not args.base.is_dir():
        raise SystemExit(f"Base Laya checkpoint does not exist: {args.base}")
    if args.validation is not None and not args.validation.is_file():
        raise SystemExit(f"Validation data does not exist: {args.validation}")

    config = TrainConfig(
        epochs=args.epochs,
        micro_batch=args.micro_batch,
        grad_accum=args.grad_accum,
        head_lr=args.head_lr,
        loss="soft-ce",
        freeze_encoder=True,
        seed=args.seed,
        # Deliberately no internal train calibration.  A separate validation
        # file is the sole source for any finance temperature or gate threshold.
        calib_max=0,
        calib_frac=0.0,
        eval_data=str(args.validation) if args.validation is not None else None,
    )
    config.validate()

    if not args.run:
        summary = dry_run(data=str(args.data), model_dir=str(args.base), config=config)
        print("Mode: dry-run only; no weights loaded and no checkpoint written.")
        print("Internal calibration items: 0 (validation-only calibration policy).")
        print("Next requirement for --run: a separately labeled validation JSONL.")
        return

    summary = finetune(
        data=str(args.data),
        model_dir=str(args.base),
        output_dir=str(args.out),
        config=config,
        device=args.device,
    )
    print(f"Training complete: {summary['output_dir']}")
    print(f"Train items: {summary['train_items']}")
    print(f"Validation items: {summary['eval_items']}")
    print("No finance temperature or routing threshold has been selected by this script.")


if __name__ == "__main__":
    main()
