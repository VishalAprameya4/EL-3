"""Download the raw datasets for the router into data/raw/.

Files come from each dataset's auto-converted parquet branch on Hugging Face
(`refs/convert/parquet`). We record the exact commit + a sha256 for every file in
data/raw/manifest.json so anyone can check they have the same data.

Usage:
    source .venv/bin/activate
    python scripts/download_datasets.py            # download everything
    python scripts/download_datasets.py --list     # just show what would be downloaded
"""

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

RAW_DIR = Path("data/raw")
PARQUET_REF = "refs/convert/parquet"

# (short name, HF dataset id, config, splits we need)
DATASETS = [
    # short factual
    ("triviaqa", "mandarjoshi/trivia_qa", "rc.nocontext", ["train", "validation"]),  # test has no answers
    ("nq_open", "google-research-datasets/nq_open", "nq_open", ["train", "validation"]),
    # maths
    ("gsm8k", "openai/gsm8k", "main", ["train", "test"]),
    *[("math", "EleutherAI/hendrycks_math", subject, ["train", "test"]) for subject in [
        "algebra", "counting_and_probability", "geometry", "intermediate_algebra",
        "number_theory", "prealgebra", "precalculus",
    ]],
    # general knowledge (business/economics get pulled out into finance later)
    ("mmlu_pro", "TIGER-Lab/MMLU-Pro", "default", ["validation", "test"]),
    # finance
    ("bizbench", "kensho/bizbench", "default", ["test"]),  # FinKnow lives in test only
    *[("mmlu", "cais/mmlu", subject, ["dev", "validation", "test"]) for subject in [
        "professional_accounting", "high_school_macroeconomics",
        "high_school_microeconomics", "econometrics",
    ]],
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", action="store_true", help="only print the plan")
    args = parser.parse_args()

    api = HfApi()
    manifest = {"downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "files": []}
    parquet_files = {}  # dataset id -> (commit, list of files on the parquet branch)

    for short, repo, config, splits in DATASETS:
        if repo not in parquet_files:
            info = api.dataset_info(repo, revision=PARQUET_REF, files_metadata=False)
            files = api.list_repo_files(repo, repo_type="dataset", revision=PARQUET_REF)
            parquet_files[repo] = (info.sha, files)
        commit, files = parquet_files[repo]

        for split in splits:
            # layout on the parquet branch: <config>/<split>/0000.parquet (sometimes more shards)
            shards = sorted(f for f in files if f.startswith(f"{config}/{split}/") and f.endswith(".parquet"))
            if not shards:
                raise SystemExit(f"no parquet files for {repo} {config}/{split}")

            for shard in shards:
                dest = RAW_DIR / short / config / split / Path(shard).name
                if args.list:
                    print(f"{repo:36} {shard:50} -> {dest}")
                    continue

                cached = hf_hub_download(repo, shard, repo_type="dataset", revision=commit)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(cached, dest)
                manifest["files"].append({
                    "name": short, "repo": repo, "config": config, "split": split,
                    "parquet_commit": commit, "file": str(dest),
                    "bytes": dest.stat().st_size, "sha256": sha256(dest),
                })
                print(f"ok  {dest}  ({dest.stat().st_size / 1e6:.1f} MB)")

    if not args.list:
        out = RAW_DIR / "manifest.json"
        out.write_text(json.dumps(manifest, indent=2) + "\n")
        total = sum(f["bytes"] for f in manifest["files"]) / 1e6
        print(f"\n{len(manifest['files'])} files, {total:.0f} MB -> {out}")


if __name__ == "__main__":
    main()
