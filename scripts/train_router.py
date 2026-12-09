"""Complete Laya router training pipeline (with --dry-run preflight).

Trains 3 independent seeds (0, 1, 2) using full fine-tuning on train.jsonl,
evaluates and calibrates on dev.jsonl only, selects the best non-collapsed seed,
and writes thresholds.json, calibration.json, and training_report.json.

IMPORTANT: Never uses test split. Use --dry-run to validate data + GPU memory without training.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_router import score_dev_checkpoint  # noqa: E402
from prepare_laya_data import prepare_splits  # noqa: E402
from router_utils import (  # noqa: E402
    DEFAULT_QUESTION_CONFIG,
    PINNED_MODEL_ID,
    PINNED_REVISION,
    load_router_question,
    resolve_pinned_model_dir,
)

EFFECTIVE_BATCH_SIZE = 64
DEFAULT_SEEDS = (0, 1, 2)
DEFAULT_ARTIFACTS_DIR = Path("artifacts/laya_router")


def collect_environment_info() -> Dict[str, Any]:
    import laya
    import torch
    import transformers

    gpu_info = {"cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_info.update({
            "device_name": torch.cuda.get_device_name(0),
            "total_vram_mb": round(props.total_memory / (1024**2), 1),
        })
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "laya": laya.__version__,
        "gpu": gpu_info,
    }


def make_train_config(
    *,
    seed: int = 0,
    epochs: int = 4,
    micro_batch: int = 8,
    eval_data: str | None = None,
    amp: str | None = "bf16",
    gradient_checkpointing: bool | None = True,
) -> Any:
    from laya.train import TrainConfig

    if EFFECTIVE_BATCH_SIZE % micro_batch != 0:
        raise ValueError(f"micro_batch ({micro_batch}) must divide effective batch size {EFFECTIVE_BATCH_SIZE}")
    grad_accum = EFFECTIVE_BATCH_SIZE // micro_batch

    return TrainConfig(
        epochs=epochs,
        micro_batch=micro_batch,
        grad_accum=grad_accum,
        loss="rlcd",
        freeze_encoder=False,
        shuffle_options=("choice",),
        calib_frac=0.0,
        seed=seed,
        amp=amp,
        gradient_checkpointing=gradient_checkpointing,
        eval_data=eval_data,
    )


def gpu_step_preflight(
    model_dir: str,
    train_jsonl: Path,
    micro_batch: int = 8,
    amp: str | None = "bf16",
    gradient_checkpointing: bool | None = True,
) -> Dict[str, Any]:
    """Run a single representative forward+backward step on GPU to verify VRAM fit without training."""
    import laya.train as lt
    import torch

    if not torch.cuda.is_available():
        return {"ran": False, "reason": "CUDA not available"}

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model, tok, cfg = lt.load_checkpoint(model_dir)
    if gradient_checkpointing and hasattr(model.encoder, "gradient_checkpointing_enable"):
        model.encoder.gradient_checkpointing_enable()
    model.to("cuda")
    model.train()

    seq_len = int(cfg.get("max_len", 512))
    input_ids = torch.randint(0, tok.vocab_size, (micro_batch, seq_len), device="cuda")
    attention_mask = torch.ones((micro_batch, seq_len), dtype=torch.long, device="cuda")

    amp_dtype = torch.bfloat16 if amp == "bf16" else (torch.float16 if amp == "fp16" else None)
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
        out = model.encoder(input_ids=input_ids, attention_mask=attention_mask)
        loss = out.last_hidden_state.mean()
    loss.backward()

    peak_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 1)
    total_mb = round(torch.cuda.get_device_properties(0).total_memory / (1024**2), 1)

    del out, loss, input_ids, attention_mask, model
    torch.cuda.empty_cache()

    return {
        "ran": True,
        "micro_batch": micro_batch,
        "grad_accum": EFFECTIVE_BATCH_SIZE // micro_batch,
        "amp": amp,
        "gradient_checkpointing": gradient_checkpointing,
        "peak_vram_mb": peak_mb,
        "total_vram_mb": total_mb,
        "fits": peak_mb < total_mb,
    }


def select_best_seed(seed_results: Dict[str, Dict[str, Any]]) -> Tuple[str, str]:
    """Select best non-collapsed seed by mean routed accuracy @(25,50,75)%, tie-break lower ECE."""
    valid = {k: v for k, v in seed_results.items() if not v["eval"]["collapsed"]}
    if not valid:
        raise RuntimeError("All seeds collapsed! Refusing to silently select a collapsed model.")
    best_key = max(
        valid,
        key=lambda k: (
            valid[k]["eval"]["mean_routed_accuracy_25_50_75"],
            -valid[k]["eval"]["calibration"]["ece_after"],
        ),
    )
    best = valid[best_key]["eval"]
    reason = (
        f"Selected {best_key} with highest non-collapsed mean routed-system accuracy "
        f"@25/50/75% = {best['mean_routed_accuracy_25_50_75']:.4f} "
        f"(dev ECE={best['calibration']['ece_after']:.4f}, AUROC={best['classification']['auroc']:.4f})."
    )
    return best_key, reason


def main() -> None:
    ap = argparse.ArgumentParser(description="Train or dry-run the Laya phase3 router.")
    ap.add_argument("--labels", type=Path, default=Path("data/labels/labels.jsonl"))
    ap.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    ap.add_argument("--question-config", type=Path, default=DEFAULT_QUESTION_CONFIG)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--amp", type=str, default="bf16", choices=["bf16", "fp16", "none"])
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="Validate data + 1-step GPU preflight without training.")
    ap.add_argument("--eval-only", action="store_true", help="Evaluate existing seed checkpoints and rebuild best/reports without training.")
    args = ap.parse_args()

    amp_val = None if args.amp == "none" else args.amp
    grad_ckpt = not args.no_grad_ckpt

    model_dir = resolve_pinned_model_dir()
    prep_dir = args.artifacts_dir / "prepared"
    prep_stats = prepare_splits(
        input_path=args.labels,
        out_dir=prep_dir,
        question_config_path=args.question_config,
        model_dir=model_dir,
    )
    train_jsonl = prep_dir / "train.jsonl"
    dev_jsonl = prep_dir / "dev.jsonl"
    dev_meta_jsonl = prep_dir / "dev_meta.jsonl"

    import laya.train as lt

    cfg0 = make_train_config(
        seed=args.seeds[0],
        epochs=args.epochs,
        micro_batch=args.micro_batch,
        eval_data=str(dev_jsonl),
        amp=amp_val,
        gradient_checkpointing=grad_ckpt,
    )

    if args.dry_run:
        dry_summary = lt.dry_run(str(train_jsonl), model_dir, config=cfg0)
        gpu_preflight = gpu_step_preflight(
            model_dir, train_jsonl, micro_batch=args.micro_batch, amp=amp_val, gradient_checkpointing=grad_ckpt
        )
        out = {
            "mode": "dry_run",
            "base_model": PINNED_MODEL_ID,
            "pinned_revision": PINNED_REVISION,
            "environment": collect_environment_info(),
            "prep_stats": prep_stats,
            "laya_dry_run": dry_summary,
            "gpu_step_preflight": gpu_preflight,
            "training_started": False,
        }
        print(json.dumps(out, indent=2))
        return

    seed_results: Dict[str, Dict[str, Any]] = {}
    for seed in args.seeds:
        seed_name = f"seed{seed}"
        out_dir = args.artifacts_dir / seed_name
        summary_file = out_dir / "train_summary.json"
        if (out_dir / "rl_agent_config.json").exists():
            print(f"Skipping training for {seed_name}: checkpoint already exists at {out_dir}", flush=True)
            train_summary = (
                json.loads(summary_file.read_text(encoding="utf-8"))
                if summary_file.exists()
                else {"resumed_existing_checkpoint": True}
            )
        elif args.eval_only:
            raise FileNotFoundError(f"--eval-only specified, but checkpoint missing at {out_dir}")
        else:
            cfg = make_train_config(
                seed=seed,
                epochs=args.epochs,
                micro_batch=args.micro_batch,
                eval_data=str(dev_jsonl),
                amp=amp_val,
                gradient_checkpointing=grad_ckpt,
            )
            train_summary = lt.finetune(str(train_jsonl), model_dir, str(out_dir), config=cfg)
            summary_file.write_text(json.dumps(train_summary, indent=2) + "\n", encoding="utf-8")
        eval_summary = score_dev_checkpoint(
            out_dir, dev_jsonl, dev_meta_jsonl, question_config_path=args.question_config
        )
        (out_dir / "dev_eval.json").write_text(json.dumps(eval_summary, indent=2) + "\n", encoding="utf-8")
        seed_results[seed_name] = {
            "seed": seed,
            "checkpoint_dir": str(out_dir),
            "train_summary": train_summary,
            "eval": eval_summary,
        }

    best_key, best_reason = select_best_seed(seed_results)
    best_src = args.artifacts_dir / best_key
    best_dst = args.artifacts_dir / "best"
    if best_dst.exists() or best_dst.is_symlink():
        if best_dst.is_symlink() or best_dst.is_file():
            best_dst.unlink()
        else:
            shutil.rmtree(best_dst)
    shutil.copytree(best_src, best_dst)

    best_eval = seed_results[best_key]["eval"]
    dev_temp = float(best_eval["calibration"]["temperature"])
    best_cfg_path = best_dst / "rl_agent_config.json"
    best_cfg = json.loads(best_cfg_path.read_text(encoding="utf-8"))
    best_cfg["temperature"] = [dev_temp, 1.0, 1.0]
    best_cfg["temperature_by_options"] = {}
    best_cfg_path.write_text(json.dumps(best_cfg, indent=2) + "\n", encoding="utf-8")

    (args.artifacts_dir / "thresholds.json").write_text(
        json.dumps(best_eval["thresholds"], indent=2) + "\n", encoding="utf-8"
    )
    (args.artifacts_dir / "calibration.json").write_text(
        json.dumps(best_eval["calibration"], indent=2) + "\n", encoding="utf-8"
    )

    report = {
        "base_model": PINNED_MODEL_ID,
        "pinned_revision": PINNED_REVISION,
        "environment": collect_environment_info(),
        "question_config": load_router_question(args.question_config),
        "dataset": prep_stats,
        "training_config": {
            "epochs": args.epochs,
            "micro_batch": args.micro_batch,
            "grad_accum": EFFECTIVE_BATCH_SIZE // args.micro_batch,
            "effective_batch_size": EFFECTIVE_BATCH_SIZE,
            "loss": "rlcd",
            "freeze_encoder": False,
            "shuffle_options": ["choice"],
            "amp": amp_val,
            "gradient_checkpointing": grad_ckpt,
            "seeds": list(args.seeds),
        },
        "seeds": seed_results,
        "best_seed": best_key,
        "best_seed_reason": best_reason,
        "thresholds": best_eval["thresholds"],
        "calibration": best_eval["calibration"],
        "flip_test": best_eval["flip_test"],
        "known_issues": [
            "English Laya checkpoint truncates messages > 432 state tokens via deterministic head+tail truncation.",
            "MCQ questions include options in the message; real chat messages do not.",
        ],
    }
    (args.artifacts_dir / "training_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(best_reason)


if __name__ == "__main__":
    main()
