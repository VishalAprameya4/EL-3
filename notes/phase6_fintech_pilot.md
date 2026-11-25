# Financial PhraseBank Laya Gate Pilot

## Status

This note records the first local fintech pilot for the EL-3 Laya correctness
gate. It is separate from downstream model selection: Laya's only decision is
whether the default `qwen2.5:1.5b` is likely to classify a finance sentence
correctly.

All generated manifests, labels, Boolean training rows, results, and future
weights are local under Git-ignored `data/`, `results/`, or `artifacts/`.

## Dataset inspection

The archive added on `upstream/main` commit `6613898` is
`Datasets/FinancialPhraseBank-v1.0.zip`. Its meaningful entries are:

| Archive entry | Encoding | Physical records |
|---|---|---:|
| `FinancialPhraseBank-v1.0/README.txt` | UTF-8 | — |
| `FinancialPhraseBank-v1.0/License.txt` | ASCII | — |
| `FinancialPhraseBank-v1.0/Sentences_50Agree.txt` | ISO-8859-1 | 4,846 |
| `FinancialPhraseBank-v1.0/Sentences_66Agree.txt` | ISO-8859-1 | 4,217 |
| `FinancialPhraseBank-v1.0/Sentences_75Agree.txt` | ISO-8859-1 | 3,453 |
| `FinancialPhraseBank-v1.0/Sentences_AllAgree.txt` | ISO-8859-1 | 2,264 |

The ZIP also contains macOS `__MACOSX` resource-fork entries. The README says
the reference files overlap, identifies the overall collection as 4,840
sentences, and specifies the record format:

```text
sentence@sentiment
```

where sentiment is exactly `positive`, `neutral`, or `negative`. The physical
line count in `Sentences_50Agree.txt` is 4,846; this note reports that observed
archive count rather than treating it as interchangeable with the README's
collection-level figure.

This pilot uses **only** `Sentences_75Agree.txt`; it does not combine agreement
subsets.

## Deterministic data policy

`scripts/prepare_financial_phrasebank.py` decodes the selected member directly
from the ZIP and makes a local manifest. A normalized-sentence SHA-256 defines
`sentence_group_id`; each repeated source sentence gets a stable occurrence
suffix in `item_id`. The group hash assigns all duplicates together to a
versioned 80/10/10 train/validation/test split.

The observed 75%-agreement manifest contains:

| Measure | Count |
|---|---:|
| Rows | 3,453 |
| Unique sentence groups | 3,448 |
| Duplicate groups | 5 |
| Rows beyond first duplicate occurrence | 5 |
| Train / validation / held-out test | 2,741 / 356 / 356 |
| Positive / neutral / negative gold labels | 887 / 2,146 / 420 |

The test rows are present in the manifest but cannot be selected by the local
labeling or Laya-export commands.

## Pinned Qwen labeling run

The installed local model is `qwen2.5:1.5b`, digest
`65ec06548149b04c096a120e4a6da9d4017ea809c91734ea5631e89f96ddc57b`
(986,061,892 bytes reported by Ollama). The fixed prompt version is
`financial-phrasebank-sentiment-v1`; it asks for exactly one lowercase word:
`positive`, `neutral`, or `negative`.

The request pins `temperature=0.0`, `top_p=1.0`, `top_k=1`, `seed=42`,
`num_predict=8`, `num_ctx=2048`, and `repeat_penalty=1.0`. The JSONL retains
the raw reply, strict parsed prediction, gold label, runtime status, malformed
status, correctness label, and Laya target (`YES` for a match, `NO` for a
mismatch). Runtime failures and malformed successful replies are separately
marked `ungradable`.

Laya's future input is the source sentence only. Its record field
`laya_input` does not contain the raw Qwen reply, gold sentiment, parsed
prediction, or correctness target.

### Completed local runs

| Run | Training rows | Correct | Wrong | Ungradable | Graded accuracy | Elapsed |
|---|---:|---:|---:|---:|---:|---:|
| Smoke | 10 | 9 | 1 | 0 | 90.0% | 1.458 s |
| Reproducible pilot | 100 | 91 | 9 | 0 | 91.0% | 3.368 s for the 90 newly attempted rows |

The smoke audit was fully parseable:

| Row | Gold | Parsed Qwen sentiment | Outcome | Latency (s) |
|---:|---|---|---|---:|
| 1 | neutral | neutral | correct | 1.106 |
| 2 | neutral | neutral | correct | 0.039 |
| 3 | neutral | neutral | correct | 0.039 |
| 4 | neutral | neutral | correct | 0.041 |
| 5 | neutral | neutral | correct | 0.036 |
| 6 | positive | positive | correct | 0.039 |
| 7 | negative | negative | correct | 0.040 |
| 8 | neutral | negative | wrong | 0.038 |
| 9 | neutral | neutral | correct | 0.040 |
| 10 | neutral | neutral | correct | 0.037 |

A repeated `--limit 100` command made zero new inference calls, confirming
resumption rather than duplicate completion records.

The 100-item pilot has only 9 observed NO targets (9%). That demonstrates the
pipeline, but it is not enough to train or trust a finance correctness gate:
an always-YES classifier would already achieve 91% binary training accuracy.

## Laya Boolean export and dry run

`scripts/export_finance_laya_data.py` converted the 100 graded training labels
to Laya's JSONL shape:

```json
{
  "state": "<financial news sentence only>",
  "questions": {"qwen_finance_sentiment_correct": {"type": "noul", "...": "..."}},
  "expected": {"qwen_finance_sentiment_correct": true}
}
```

It produced 91 `true` / 9 `false` targets and rejects test or ungradable rows.
The local public Laya base is structurally separate from teammate artifacts and
was used only for a no-weight-load dry run. The Laya source at
`/Users/surya/refs/laya` reports version `0.4.11`; the dry run completed with:

```text
100 rows read, 100 valid items, skipped: {}
100 train items, effective batch up to 16, 56 optimizer updates over 8 epochs
internal calibration items: 0
```

The wrapper `scripts/train_finance_laya.py` defaults to dry-run and refuses to
train without a separate validation file. It deliberately sets
`calib_max=0` and `calib_frac=0.0`: finance temperature fitting and the
Qwen-acceptance threshold must be selected from validation predictions only,
not train or test. No finance Laya weights were trained in this pilot.

The checked RouteLLM environment has Torch `2.14.1` with MPS support built but
not available at runtime. The wrapper therefore refuses `--run --device mps`
in that environment rather than silently using CPU. Create an MPS-compatible
Python environment before approving a local Apple Silicon fine-tune; no CPU
fallback or long training job was started here.

## Teammate Experiment 2 checkpoint

`upstream/feat/laya-training` documents the desired artifact as:

```text
artifacts/laya_correctness_router/checkpoint_unfrozen_final2/
```

It describes a typed Boolean (`noul`) correctness decision with the final two
encoder layers, `final_norm`, and decision head unfrozen. The actual checkpoint
directory, its serialized `rl_agent_config.json`, and the documentation's
supporting local outputs were not present in this checkout or Git history.
Therefore no Experiment 2 known-prediction verification or finance validation
scoring was run. The public base must not be reported as that teammate-trained
checkpoint.

Request a complete archive of:

```text
artifacts/laya_correctness_router/checkpoint_unfrozen_final2/
```

including its weights, `encoder/`, tokenizer files, and
`rl_agent_config.json`, plus the sibling
`inference_verification.json`, `split_manifest.json`,
`val_predictions_exp2.jsonl`, `validation_metrics_exp2.json`, and
`routing_threshold_evaluation_exp2.json`. The checkpoint config and
verification file are necessary to recover and independently check the exact
inference configuration and known prediction.

## Prepared next run (not executed)

First collect more deterministic train labels and a separate validation label
set; do not label the held-out test set:

```bash
source /Users/surya/routellm-clone/.venv/bin/activate
python scripts/label_financial_phrasebank.py --split train --limit 1200
python scripts/label_financial_phrasebank.py --split validation --limit 356 --output data/financial_phrasebank_75/qwen2.5-1.5b_validation_labels.jsonl
python scripts/export_finance_laya_data.py --labels data/financial_phrasebank_75/qwen2.5-1.5b_validation_labels.jsonl --split validation --output data/financial_phrasebank_75/laya_boolean_validation.jsonl
```

The observed warm inference rate was approximately 0.037 seconds per row
(3.368 seconds / 90 rows), so expanding from 100 to 1,200 train rows projects
about 41 seconds of additional Qwen time plus startup. This is an extrapolation,
not a guarantee. At the pilot's observed 9% error rate, 1,200 rows would
*expect* roughly 108 NO targets, but the actual rate must be measured.

After reviewing label balance and the validation export, validate the exact
training configuration without loading weights:

```bash
source /Users/surya/routellm-clone/.venv/bin/activate
PYTHONPATH=/Users/surya/refs/laya python scripts/train_finance_laya.py \
  --validation data/financial_phrasebank_75/laya_boolean_validation.jsonl
```

The later actual run requires explicit approval because it loads the 804 MB
base weights and performs MPS training. It also requires an environment where
`torch.backends.mps.is_available()` is true. It writes to a new, Git-ignored
output directory and preserves both the public base and any teammate checkpoint:

```bash
source /Users/surya/routellm-clone/.venv/bin/activate
PYTHONPATH=/Users/surya/refs/laya python scripts/train_finance_laya.py \
  --validation data/financial_phrasebank_75/laya_boolean_validation.jsonl \
  --run
```

Use only validation predictions to fit a finance temperature (if needed) and
choose the `noul` probability threshold for accepting Qwen. Keep test rows
unread by those decisions until one final held-out evaluation.

No finance-training runtime estimate is claimed yet: the dry run establishes a
56-update budget for the 100-row pilot but provides no MPS update timing.
