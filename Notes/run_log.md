# Run log

Exact versions of everything we run. Add a line whenever something changes or a big run happens.

## Machine (Pavan's laptop)
- GPU: RTX 3050 Laptop, 6 GB (driver 615.78.08)
- Fedora 44, kernel 7.2.13
- Python 3.14.8

## Python env (`.venv`, see `requirements.txt`)
- laya 0.5.6, vegaml 0.20.1 (both Apache-2.0, `vegaml-learn` NOT installed)
- torch 2.14.0+cu130, transformers 5.17.0
- numpy 2.5.3, scikit-learn 1.9.1, huggingface_hub 1.33.0
- `.venv` reuses the system torch (`--system-site-packages`), so torch isn't pinned by pip

## Ollama (0.34.2)
| role | model | digest | quant |
|---|---|---|---|
| weak | qwen2.5:1.5b | `65ec06548149…ddc57b` | Q4_K_M |
| strong | qwen2.5:7b | `845dbda0ea48…0b697e` | Q4_K_M |
| 2nd judge | llama3.1:8b | `46e0c10c039e…a666e` | Q4_K_M |

Full digests: `curl -s localhost:11434/api/tags`

## Laya checkpoints
| checkpoint | HF revision | size |
|---|---|---|
| `convaiinnovations/laya` (English) | `246177e5cb70334c9831c0730864a93c836aac8f` | ~846 MB |
| multilingual / typed-decisions | not downloaded yet | |

CPU test (English, untrained, 10 threads): load 22.7 s, ~132 ms short msg / ~182 ms longer msg, peak RAM ~2.4 GB

## Datasets (`scripts/download_datasets.py` → `data/raw/`, checksums in `data/raw/manifest.json`)
| dataset | parquet commit | rows we have |
|---|---|---|
| TriviaQA rc.nocontext | `bd67746ffd85` | train 138,384 / val 17,944 |
| NQ-Open | `5314128a9455` | train 87,925 / val 3,610 |
| GSM8K main | `a05f38c23a0e` | train 7,473 / test 1,319 |
| MATH (7 subjects) | `fe39eaeb3783` | train 7,500 / test 5,000 |
| MMLU-Pro | `1a0c0efb678d` | val 70 / test 12,032 |
| BizBench | `c3496f4a6edd` | test 4,673 (FinKnow = 744 of these) |
| MMLU (4 finance subjects) | `d183e18c31b6` | dev 20 / val 112 / test 1,024 |

## Log
- 2026-11-29 – `phase3` branch, stale files removed, laya 0.5.6 installed in `.venv`
- 2026-11-29 – pulled qwen2.5:7b (7.6B, Q4_K_M, 4.7 GB)
- 2026-11-29 – Ollama service override: `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0` (`/etc/systemd/system/ollama.service.d/override.conf`)
- 2026-11-29 – GPU fit test: both Qwens only stay loaded at ctx 2048, with 1.5B ~93% on CPU. Decision: 1.5B on CPU on this laptop, demo on an 8 GB machine.
- 2026-11-29 – Laya English downloaded, CPU test ~130–180 ms/decision. Token lengths measured (see router design note).
- 2026-11-29 – raw datasets downloaded: 35 files, 84 MB. Added pyarrow 26.0.1 to `.venv`.
- 2026-12-01 – Vishal training machine (WSL2 Linux, Python 3.12.3, RTX 5060 Laptop 8 GB): installed `laya==0.5.6`, `vegaml==0.20.5`, `torch==2.15.0+cu132`, `transformers==5.24.1`, `numpy==2.5.3`, `scikit-learn==1.9.1`, `pyarrow==26.0.1`, `scipy==1.18.1`.
- 2026-12-01 – 100-question AI-assisted train audit (`data/labels/ai_label_audit.csv`): 95/100 exact agreement (97/100 on `strong_needed`); fixed `unwrap()` trailing-period-after-delimiter bug in `scripts/grade_answers.py` (`GRADER_VERSION = g2`), re-graded existing answers, and regenerated `data/labels/labels.jsonl` (5,997 rows: 4,193 train / 904 dev / 900 test) using frozen `data/labels/splits.json`.
- 2026-12-02 – Trained Laya (`convaiinnovations/laya` @ `246177e5cb70334c9831c0730864a93c836aac8f`) across 3 seeds (`0, 1, 2`, 4 epochs, RLCD, `freeze_encoder=False`, `micro_batch=4`, `grad_accum=16`, effective batch 64, `bf16`, gradient checkpointing, `shuffle_options=("choice",)`, max 432 state tokens via shared head+tail truncation).
  - Dev evaluation & raw-logit calibration (`T=5.0`, clamped at `TEMP_MAX`): `seed0` mean routed accuracy @25/50/75% = `0.5118` (AUROC `0.6643`, ECE `0.2702`, flip rate `12.28%`); `seed1` = `0.5092` (AUROC `0.6487`, ECE `0.2498`, flip rate `9.62%`); `seed2` = `0.5103` (AUROC `0.6522`, ECE `0.2281`, flip rate `7.85%`). Selected `seed0` → `artifacts/laya_router/best/`.
- 2026-12-02 – Single held-out test evaluation (`scripts/evaluate_test.py`, 900 test items, saved to `artifacts/laya_router/test_evaluation.json`):
  - Test baselines: Always Weak `29.56%`, Always Strong `60.78%`, Oracle `65.78%`.
  - Laya (`seed0`) vs Random / TF-IDF+LR: `@25%` `42.33%` vs `37.36%` / `44.11%` (share `24.33%`); `@50%` `49.00%` vs `45.17%` / `51.22%` (share `46.67%`); `@75%` `54.33%` vs `52.97%` / `55.89%` (share `71.00%`). AUROC: Laya `0.6296` vs TF-IDF `0.6665`.
  - Pass marks: (a) Decisions FAIL (beats Random at 25%/50% CI > 0, trails TF-IDF by 1.56–2.22 pp); (b) Calibration PASS (all shares within ±5 pp); (c) Overhead PASS on GPU (Laya median `19.32 ms` vs 1.5B median `360.0 ms` = `5.37%`).
