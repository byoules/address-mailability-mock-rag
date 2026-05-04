# Address Mailability Mock RAG Pipeline

## TL;DR

This project evaluates whether an LLM can classify and clean messy `raw_address` strings using a small set of human-labeled mock examples.

The pipeline is designed for an LLM accessed through an API, especially an OpenAI-compatible Chat Completions API. It can also work with local or self-hosted models if they expose an OpenAI-compatible `/v1` API.

Note: I ran this with a local LLM (OpenAI's OSS 120B), however, I set this up so that it could be easily used via an API Call to GPT, Claude, Gemini models, etc. If data privacy is a concern, I definitely recommend going with local LLMs. 

### What it does

1. Loads mock labeled examples from `data/mock_reference_examples.csv`.
2. Randomly holds out a test sample, defaulting to a 20% evaluation split.
3. Uses the remaining examples as a lightweight RAG reference set.
4. Runs two separate LLM prompts:
   - **Prompt 1:** classify the held-out `raw_address`
   - **Prompt 2:** clean the address only if it was classified as `fixable`
5. Compares LLM outputs against the human labels in the held-out sample.
6. Writes results to `data/mock_evaluation_results.csv`.

### Quick start

```bash
pip install -r requirements.txt
```

Edit `config.yaml` first:

```yaml
ai_server:
  base_url: "https://api.openai.com/v1"      # Example OpenAI API base URL
  api_key: "REPLACE_WITH_API_KEY"            # Example: "sk-proj-..."
  default_model: "gpt-4.1-mini"              # Example OpenAI model name
```

Then run:

```bash
python scripts/classify_with_rag.py
```

### Local or self-hosted model example

Use this style if your local/self-hosted model exposes an OpenAI-compatible API:

```yaml
ai_server:
  base_url: "http://localhost:5003/v1"       # Example local OpenAI-compatible API URL
  api_key: "local-dev-key"                   # Whatever your local server expects
  default_model: "oss-120b"                  # Example local model name
```

---

## Purpose

This project is a small, mock-data workflow for testing whether an LLM can learn address-cleaning behavior from examples at runtime.

It is not fine-tuning. It does not train model weights.

Instead, it uses a RAG-like approach:

```text
mock_reference_examples.csv
        ↓
random holdout split
        ↓
80% reference examples for retrieval
20% held-out evaluation examples
        ↓
retrieve similar examples
        ↓
Prompt 1: classify raw_address
        ↓
Prompt 2: clean raw_address only when fixable
        ↓
compare LLM output to human labels
```

The goal is to answer questions like:

- Can the LLM distinguish `valid_as_is`, `fixable`, and `missing_too_much`?
- Can it identify when a row needs human review?
- Can it clean fixable address strings without inventing new address components?
- How well does it perform on held-out examples it did not retrieve directly?

---

## Intended use

This pipeline is intended for use with an LLM through an API.

The default example uses the OpenAI API:

```yaml
base_url: "https://api.openai.com/v1"
default_model: "gpt-4.1-mini"
```

However, the script uses the OpenAI Python client interface, so it can also work with local or self-hosted models if they expose an OpenAI-compatible Chat Completions API.

Examples include:

- OpenAI API
- Local OpenAI-compatible inference servers
- Self-hosted model gateways
- Internal model APIs that implement `/v1/chat/completions`

---

## Project structure

```text
address_mailability_mock_rag/
  config.yaml
  requirements.txt
  README.md
  data/
    mock_reference_examples.csv
    mock_evaluation_results.csv        # created after running
  scripts/
    classify_with_rag.py
```

All included datasets are mock data. File names include `mock` to make that clear.

---

## Configuration

Edit `config.yaml` before running.

```yaml
ai_server:
  base_url: "https://api.openai.com/v1"      # Example OpenAI API base URL
  api_key: "REPLACE_WITH_API_KEY"            # Example: "sk-proj-..."
  default_model: "gpt-4.1-mini"              # Example OpenAI model name

retrieval:
  method: tfidf                              # Current retrieval method
  top_k: 6                                   # Number of examples retrieved per prompt
  sample_frac: 0.20                          # 20% held-out evaluation split
  random_seed: 42                            # Reproducible random sample

paths:
  reference_examples: data/mock_reference_examples.csv
  evaluation_results: data/mock_evaluation_results.csv
```

### Placeholder checks

The script checks for placeholder values. If `base_url`, `api_key`, or `default_model` still look like defaults, it will stop and tell you to edit `config.yaml`.

For example, these are treated as placeholders:

```text
REPLACE_WITH_API_KEY
REPLACE_WITH_AI_SERVER_BASE_URL
REPLACE_WITH_MODEL_NAME
```

---

## Input dataset

The main input is:

```text
data/mock_reference_examples.csv
```

Required columns:

| Column | Meaning |
|---|---|
| `example_id` | Unique example ID |
| `raw_address` | Original messy or clean address string |
| `mailability_label` | Human label: `valid_as_is`, `fixable`, or `missing_too_much` |
| `cleaned_address_expected` | Human expected cleaned address, blank for `missing_too_much` |
| `human_reason` | Short explanation of the human label |

Optional columns:

| Column | Meaning |
|---|---|
| `needs_human_review` | Human expected review flag |
| `human_needs_review` | Alternative name for human review flag |
| `expected_needs_human_review` | Alternative name for human review flag |

If no human review column exists, the script derives the expected review flag from `mailability_label`:

```text
missing_too_much → TRUE
valid_as_is      → FALSE
fixable          → FALSE
```

---

## Labels

### `valid_as_is`

The address is already clean enough to mail.

Example:

```text
3400 Spruce St Lab 6C
```

### `fixable`

The address contains extra text, but the usable address can be confidently recovered.

Example:

```text
ATTN Trials Office 9500 Euclid Ave
```

Expected cleaned address:

```text
9500 Euclid Ave
```

### `missing_too_much`

The address is incomplete, ambiguous, conflicting, obsolete, uncertain, or not confidently mailable.

Example:

```text
9500 Euclid Ave Ste A120 or A121
```

Expected cleaned address is blank because the model should not guess.

---

## How the pipeline works

### Step 1: Split the mock reference examples

The script randomly samples a held-out evaluation set using `sample_frac`.

With the default:

```yaml
sample_frac: 0.20
```

the split is:

```text
80% RAG reference examples
20% held-out evaluation examples
```

The held-out rows are removed from retrieval, so the exact row being evaluated is not available as a RAG example.

### Step 2: Retrieve similar examples

For each held-out row, the script retrieves the top `top_k` most similar examples from the remaining reference set.

The current retrieval method is TF-IDF.

This is lightweight and easy to inspect. It does not require a vector database.

### Step 3: Classify with the LLM

The first prompt asks only for classification.

It returns:

```json
{
  "mailability_label": "fixable",
  "confidence": 0.97,
  "needs_human_review": false,
  "reason": "Contains removable ATTN text; the core address remains complete."
}
```

### Step 4: Clean only fixable rows

The second prompt runs only when the LLM classified the row as `fixable`.

For `valid_as_is`, the script copies `raw_address` into `llm_cleaned_raw_address`.

For `missing_too_much`, the script leaves `llm_cleaned_raw_address` blank.

### Step 5: Evaluate against human labels

The output includes comparison fields:

| Column | Meaning |
|---|---|
| `label_match` | Human label equals LLM label |
| `review_match` | Human review flag equals LLM review flag |
| `cleaned_match_all_rows` | Cleaned output matches expected output across all rows |
| `cleaned_match_mailable_rows` | Cleaned output matches expected output for `valid_as_is` and `fixable` rows |
| `cleaned_match_fixable_only` | Cleaned output matches expected output only for `fixable` rows |
| `missing_too_much_empty_clean_match` | LLM correctly left cleaned address blank for `missing_too_much` rows |

---

## Output

The script writes:

```text
data/mock_evaluation_results.csv
```

Main output columns:

| Column | Meaning |
|---|---|
| `example_id` | Held-out example ID |
| `raw_address` | Raw address being evaluated |
| `human_mailability_label` | Human/reference label |
| `human_needs_human_review` | Human/reference review flag |
| `human_cleaned_address_expected` | Expected cleaned address |
| `llm_mailability_label` | LLM classification |
| `llm_classification_confidence` | LLM classification confidence |
| `llm_classification_reason` | LLM classification explanation |
| `llm_needs_human_review` | LLM review flag |
| `llm_cleaned_raw_address` | LLM cleaned address |
| `llm_cleaning_confidence` | LLM cleaning confidence |
| `llm_cleaning_reason` | LLM cleaning explanation |
| `label_match` | Classification correctness |
| `review_match` | Review-flag correctness |
| `cleaned_match_*` | Cleaning correctness metrics |
| `llm_error` | Error message, if any |

All fields created by the LLM are prefixed with `llm_`.

---

## Metrics printed to the console

After running, the script prints:

```text
Label accuracy
Review accuracy
Cleaned accuracy, all rows
Cleaned accuracy, mailable rows only
Fixable cleaning accuracy only
Missing-too-much empty-clean rate
```

The most important cleaning metric is usually:

```text
Fixable cleaning accuracy only
```

That measures whether the LLM correctly cleaned rows where cleanup was actually required.

---

## Running the script

Default run:

```bash
python scripts/classify_with_rag.py
```

Use an explicit 80/20 split:

```bash
python scripts/classify_with_rag.py --sample-frac 0.20 --seed 42
```

Run only a few held-out rows for testing:

```bash
python scripts/classify_with_rag.py --sample-frac 0.20 --seed 42 --limit 5
```

Override paths:

```bash
python scripts/classify_with_rag.py \
  --reference data/mock_reference_examples.csv \
  --output data/mock_evaluation_results.csv
```

---

## Notes on API compatibility

This project uses the OpenAI Python client:

```python
from openai import OpenAI
```

For OpenAI:

```yaml
base_url: "https://api.openai.com/v1"
api_key: "sk-proj-..."
default_model: "gpt-4.1-mini"
```

For a local OpenAI-compatible server:

```yaml
base_url: "http://localhost:5003/v1"
api_key: "local-dev-key"
default_model: "oss-120b"
```

Your local server must support an endpoint compatible with Chat Completions.

The script tries JSON mode first:

```python
response_format={"type": "json_object"}
```

If the API does not support JSON mode, the script retries without it.

---

## Safety and mock data

This package is intended to use mock examples only.

Before publishing or sharing:

- Keep dataset filenames clearly marked with `mock`.
- Do not include real API keys.
- Do not include internal hostnames.
- Do not include private addresses or person names from real data.
- Use `config.yaml` placeholders or a `config.example.yaml` for public repositories.

Recommended public placeholder config:

```yaml
ai_server:
  base_url: "https://api.openai.com/v1"      # Example OpenAI API base URL
  api_key: "REPLACE_WITH_API_KEY"            # Example: "sk-proj-..."
  default_model: "gpt-4.1-mini"              # Example OpenAI model name
```

---

## Troubleshooting

### The script says to edit `config.yaml`

One or more required settings still has a placeholder value.

Check:

```yaml
ai_server:
  base_url: "https://api.openai.com/v1"
  api_key: "REPLACE_WITH_API_KEY"
  default_model: "gpt-4.1-mini"
```

Replace `REPLACE_WITH_API_KEY` with a real key before running against a real API.

### JSON parsing errors

The script asks the model for valid JSON and tries one repair prompt if needed.

If errors continue, try a model that follows structured output instructions more reliably.

### Cleaning output looks wrong

The script checks for obvious bad cleaning outputs, including:

- truncated explanations ending in `...` or `…`
- cleaned values that look like explanations
- cleaned addresses that are not substrings of the original raw address

Bad cleaning outputs are marked in `llm_error`.

### Scores look too high

If the dataset is small, an 80/20 split may still produce only a few evaluation rows.

For more reliable estimates:

- add more mock examples
- run multiple seeds
- review per-row outputs, not only aggregate metrics

Example:

```bash
python scripts/classify_with_rag.py --sample-frac 0.20 --seed 1
python scripts/classify_with_rag.py --sample-frac 0.20 --seed 2
python scripts/classify_with_rag.py --sample-frac 0.20 --seed 3
```
