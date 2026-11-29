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
- not downloaded yet

## Log
- 2026-11-29 – `phase3` branch, stale files removed, laya 0.5.6 installed in `.venv`
- 2026-11-29 – pulled qwen2.5:7b (7.6B, Q4_K_M, 4.7 GB)
- 2026-11-29 – Ollama service override: `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0` (`/etc/systemd/system/ollama.service.d/override.conf`)
- 2026-11-29 – GPU fit test: both Qwens only stay loaded at ctx 2048, with 1.5B ~93% on CPU. Decision: 1.5B on CPU on this laptop, demo on an 8 GB machine.
