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
