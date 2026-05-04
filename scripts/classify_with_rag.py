# file: scripts/classify_with_rag.py

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from openai import OpenAI
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


PROJECT_ROOT = Path(__file__).resolve().parents[1]

ALLOWED_LABELS = {"valid_as_is", "fixable", "missing_too_much"}

PLACEHOLDER_VALUES = {
    "",
    "REPLACE_WITH_AI_SERVER_BASE_URL",
    "REPLACE_WITH_YOUR_API_KEY",
    "REPLACE_WITH_MODEL_NAME",
    "PASTE_YOUR_API_KEY_HERE",
    "mock-api-key",
    "your_api_key",
    "YOUR_API_KEY",
    "your-model-name",
}

OUTPUT_COLUMNS = [
    "example_id",
    "raw_address",

    # Human/reference labels from held-out sample.
    "human_mailability_label",
    "human_needs_human_review",
    "human_cleaned_address_expected",
    "human_reason",

    # LLM classification output.
    "llm_mailability_label",
    "llm_classification_confidence",
    "llm_classification_reason",
    "llm_needs_human_review",

    # LLM cleaning output.
    "llm_cleaned_raw_address",
    "llm_cleaning_confidence",
    "llm_cleaning_reason",

    # Evaluation columns.
    "label_match",
    "review_match",
    "cleaned_match_all_rows",
    "cleaned_match_mailable_rows",
    "cleaned_match_fixable_only",
    "missing_too_much_empty_clean_match",

    # Error/debug.
    "llm_error",
]


CLASSIFY_SYSTEM_PROMPT = """
You classify raw address strings using human-labeled reference examples.

Use the retrieved examples as the primary source of truth.

Labels:
- valid_as_is: the raw address is already clean enough to mail.
- fixable: the raw address contains extra text, but the usable address can be confidently recovered.
- missing_too_much: the raw address is ambiguous, incomplete, conflicting, obsolete, uncertain, or not confidently mailable.

Important:
- Classify only the raw_address.
- Do not clean the address in this step.
- If the address contains removable extra text such as ATTN, c/o, call instructions, loading dock notes, person names, or operational comments, classify it as fixable.
- If the address contains uncertainty or obsolete-status text such as "old?", "old office", "formerly", "moved", "closed", "no longer valid", "TBA", "???", "maybe", or two possible units, classify it as missing_too_much.
- Do not guess missing information.
- When in doubt between fixable and missing_too_much, choose missing_too_much.

Return valid JSON only.
All property names must be in double quotes.
Do not return markdown.
Do not return any text outside the JSON.

Required JSON shape:
{
  "mailability_label": "valid_as_is | fixable | missing_too_much",
  "confidence": 0.0,
  "needs_human_review": true,
  "reason": "brief reason"
}
""".strip()


CLEAN_SYSTEM_PROMPT = """
You clean raw address strings using human-labeled reference examples.

Use the retrieved examples as the primary source of truth.

Only clean the raw_address field.

Rules:
- Remove extra text that is not part of the mailable address.
- Remove ATTN lines, person names, c/o text, call instructions, loading dock instructions, comments, and operational notes.
- Preserve valid address components such as street, room, suite, floor, building, unit, box, mail code, or department if they are part of the usable address.
- Do not add city, state, ZIP, site name, or any field not present in raw_address.
- Do not rewrite the address creatively.
- Do not abbreviate unless the abbreviation already exists in raw_address.
- Do not guess missing information.
- The cleaned_raw_address should usually be an exact substring of raw_address after removing noise.

Return valid JSON only.
All property names must be in double quotes.
Do not return markdown.
Do not return any text outside the JSON.

Required JSON shape:
{
  "cleaned_raw_address": "cleaned address string",
  "confidence": 0.0,
  "reason": "brief reason"
}
""".strip()


def load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise RuntimeError(f"Config did not load as a dictionary: {config_path}")

    return config


def project_path(path_value: str | Path) -> Path:
    path = Path(path_value)

    if path.is_absolute():
        return path

    return PROJECT_ROOT / path


def read_csv(path_value: str | Path) -> pd.DataFrame:
    path = project_path(path_value)

    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")

    df = pd.read_csv(path, dtype=str, encoding="utf-8-sig").fillna("")
    df.columns = [str(col).strip() for col in df.columns]

    return df


def write_csv(df: pd.DataFrame, path_value: str | Path) -> None:
    path = project_path(path_value)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def nudge_config_value(setting_name: str, example_value: str) -> RuntimeError:
    return RuntimeError(
        "Configuration needs to be edited before running. "
        f"Open config.yaml, set ai_server.{setting_name}, and try again. "
        f"Example for ai_server.{setting_name}: {example_value!r}"
    )


def get_client_and_model(config: dict[str, Any]) -> tuple[OpenAI, str]:
    server_cfg = config.get("ai_server", {})

    base_url = str(server_cfg.get("base_url", "")).strip()
    api_key = str(server_cfg.get("api_key", "")).strip()
    model = str(server_cfg.get("default_model", "")).strip()

    if base_url in PLACEHOLDER_VALUES:
        raise nudge_config_value(
            setting_name="base_url",
            example_value="https://api.openai.com/v1",
        )

    if api_key in PLACEHOLDER_VALUES:
        raise nudge_config_value(
            setting_name="api_key",
            example_value="sk-your-real-or-internal-token-here",
        )

    if model in PLACEHOLDER_VALUES:
        raise nudge_config_value(
            setting_name="default_model",
            example_value="oss-120b",
        )

    return OpenAI(base_url=base_url, api_key=api_key), model


def clean_string(value: Any) -> str:
    if value is None:
        return ""

    try:
        if pd.isna(value):
            return ""
    except TypeError:
        pass

    return str(value).replace("\u00a0", " ").strip()


def normalize_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value

    text = clean_string(value).lower()

    if text in {"true", "1", "yes", "y"}:
        return True

    if text in {"false", "0", "no", "n"}:
        return False

    return False


def normalize_bool_string(value: Any) -> str:
    text = clean_string(value)

    if not text:
        return ""

    lower = text.lower()

    if lower in {"true", "1", "yes", "y"}:
        return "TRUE"

    if lower in {"false", "0", "no", "n"}:
        return "FALSE"

    return text


def normalize_label(value: Any) -> str:
    text = clean_string(value).lower()

    compact = (
        text.replace("-", "_")
        .replace(" ", "_")
        .replace("?", "")
        .replace(".", "")
        .replace(":", "")
        .replace("/", "_")
        .strip()
    )

    valid_values = {
        "valid",
        "valid_as_is",
        "validasis",
        "good",
        "clean",
        "complete",
        "mailable",
        "usable",
    }

    fixable_values = {
        "fixable",
        "fix",
        "cleanable",
        "recoverable",
        "can_fix",
        "can_be_fixed",
        "repairable",
    }

    missing_values = {
        "missing_too_much",
        "missing",
        "too_much_missing",
        "insufficient",
        "ambiguous",
        "incomplete",
        "not_mailable",
        "needs_human_review",
        "human_review",
        "unusable",
    }

    if compact in valid_values:
        return "valid_as_is"

    if compact in fixable_values:
        return "fixable"

    if compact in missing_values:
        return "missing_too_much"

    return compact


def normalize_address_for_compare(value: Any) -> str:
    text = clean_string(value).lower()
    text = text.replace("\u00a0", " ")
    text = re.sub(r"\s+", " ", text)
    text = text.strip(" ,.;:")
    return text


def reason_looks_truncated(reason: Any) -> bool:
    text = clean_string(reason)
    return text.endswith("...") or text.endswith("…")


def normalize_for_substring_check(value: Any) -> str:
    text = clean_string(value).lower()
    text = text.replace("\u00a0", " ")
    text = re.sub(r"\s+", " ", text)
    text = text.strip(" ,.;:")
    return text


def cleaned_address_looks_bad(cleaned: Any, raw_address: Any) -> bool:
    cleaned_text = clean_string(cleaned)
    raw_text = clean_string(raw_address)

    if not cleaned_text:
        return True

    if "..." in cleaned_text or "…" in cleaned_text:
        return True

    cleaned_lower = cleaned_text.lower()

    bad_starts = (
        "extracted",
        "removed",
        "the cleaned address",
        "cleaned address",
        "address:",
        "result:",
    )

    if cleaned_lower.startswith(bad_starts):
        return True

    cleaned_norm = normalize_for_substring_check(cleaned_text)
    raw_norm = normalize_for_substring_check(raw_text)

    if cleaned_norm and raw_norm and cleaned_norm not in raw_norm:
        return True

    return False


def extract_json_object(text: str) -> dict[str, Any]:
    text = clean_string(text)

    text = re.sub(r"^```json\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^```\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)

    if not match:
        raise ValueError(f"No JSON object found in model response: {text[:500]}")

    parsed = json.loads(match.group(0))

    if not isinstance(parsed, dict):
        raise ValueError("Model response JSON was not an object.")

    return parsed


def call_json_model(
    client: OpenAI,
    model: str,
    messages: list[dict[str, str]],
) -> dict[str, Any]:
    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0,
            response_format={"type": "json_object"},
        )
    except Exception as exc:
        message = str(exc).lower()

        json_mode_not_supported = (
            "response_format" in message
            or "unsupported" in message
            or "extra_forbidden" in message
            or "json" in message
        )

        if not json_mode_not_supported:
            raise

        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0,
        )

    content = response.choices[0].message.content or ""

    try:
        return extract_json_object(content)
    except Exception:
        repair_messages = messages + [
            {"role": "assistant", "content": content},
            {
                "role": "user",
                "content": (
                    "Rewrite your previous answer as valid JSON only. "
                    "Use double quotes around all property names. "
                    "Do not include markdown or prose. "
                    "Do not include trailing commas."
                ),
            },
        ]

        repair_response = client.chat.completions.create(
            model=model,
            messages=repair_messages,
            temperature=0,
        )

        repaired_content = repair_response.choices[0].message.content or ""
        return extract_json_object(repaired_content)


def get_needs_human_review(row: pd.Series) -> str:
    for col in [
        "needs_human_review",
        "human_needs_review",
        "expected_needs_human_review",
    ]:
        if col in row.index:
            return normalize_bool_string(row.get(col, ""))

    label = normalize_label(row.get("mailability_label", ""))
    if label == "missing_too_much":
        return "TRUE"
    if label in {"valid_as_is", "fixable"}:
        return "FALSE"

    return ""


def make_reference_text(row: pd.Series) -> str:
    return " | ".join(
        [
            f"raw_address: {clean_string(row.get('raw_address', ''))}",
            f"label: {clean_string(row.get('mailability_label', ''))}",
            f"cleaned_expected: {clean_string(row.get('cleaned_address_expected', ''))}",
            f"needs_human_review: {get_needs_human_review(row)}",
            f"reason: {clean_string(row.get('human_reason', ''))}",
        ]
    )


def build_retriever(reference_df: pd.DataFrame) -> tuple[TfidfVectorizer, Any]:
    reference_texts = [
        make_reference_text(row)
        for _, row in reference_df.iterrows()
    ]

    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=1,
    )

    matrix = vectorizer.fit_transform(reference_texts)

    return vectorizer, matrix


def retrieve_examples(
    raw_address: str,
    reference_df: pd.DataFrame,
    vectorizer: TfidfVectorizer,
    matrix: Any,
    top_k: int,
) -> pd.DataFrame:
    query_vector = vectorizer.transform([raw_address])
    scores = cosine_similarity(query_vector, matrix).ravel()

    scored = reference_df.copy()
    scored["_score"] = scores

    return (
        scored.sort_values("_score", ascending=False)
        .head(top_k)
        .drop(columns=["_score"])
    )


def format_reference_examples(examples: pd.DataFrame) -> str:
    lines = []

    for _, row in examples.iterrows():
        item = {
            "example_id": clean_string(row.get("example_id", "")),
            "raw_address": clean_string(row.get("raw_address", "")),
            "mailability_label": normalize_label(row.get("mailability_label", "")),
            "cleaned_address_expected": clean_string(
                row.get("cleaned_address_expected", "")
            ),
            "needs_human_review": get_needs_human_review(row),
            "human_reason": clean_string(row.get("human_reason", "")),
        }

        lines.append(json.dumps(item, ensure_ascii=False))

    return "\n".join(lines)


def classify_raw_address(
    raw_address: str,
    examples: pd.DataFrame,
    client: OpenAI,
    model: str,
) -> dict[str, Any]:
    user_prompt = f"""
Human-labeled reference examples:
{format_reference_examples(examples)}

New raw_address:
{json.dumps(raw_address, ensure_ascii=False)}

Classify only the new raw_address.
Return valid JSON only.
""".strip()

    result = call_json_model(
        client=client,
        model=model,
        messages=[
            {"role": "system", "content": CLASSIFY_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )

    raw_label = clean_string(result.get("mailability_label", ""))
    label = normalize_label(raw_label)

    if label not in ALLOWED_LABELS:
        raise ValueError(f"Invalid mailability_label: {raw_label!r}")

    reason = clean_string(result.get("reason", ""))

    if raw_label and raw_label != label:
        reason = (
            f"{reason} Normalized LLM label from {raw_label!r} to {label!r}."
        ).strip()

    return {
        "llm_mailability_label": label,
        "llm_classification_confidence": result.get("confidence", ""),
        "llm_classification_reason": reason,
        "llm_needs_human_review": normalize_bool(
            result.get("needs_human_review", label == "missing_too_much")
        ),
    }


def clean_raw_address(
    raw_address: str,
    examples: pd.DataFrame,
    client: OpenAI,
    model: str,
) -> dict[str, Any]:
    def run_cleaning_prompt(extra_instruction: str = "") -> dict[str, Any]:
        user_prompt = f"""
Human-labeled reference examples:
{format_reference_examples(examples)}

New raw_address:
{json.dumps(raw_address, ensure_ascii=False)}

Clean only the new raw_address.

Critical rules:
- Return only the cleaned address in cleaned_raw_address.
- Do not explain inside cleaned_raw_address.
- cleaned_raw_address must be copied from the raw_address after removing unwanted text.
- Do not invent, expand, abbreviate, or rewrite address parts.
- Do not create strings that are not present in the original raw_address.
{extra_instruction}

Return valid JSON only.
""".strip()

        return call_json_model(
            client=client,
            model=model,
            messages=[
                {"role": "system", "content": CLEAN_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )

    result = run_cleaning_prompt()

    cleaned = clean_string(result.get("cleaned_raw_address", ""))
    reason = clean_string(result.get("reason", ""))

    if reason_looks_truncated(reason) or cleaned_address_looks_bad(cleaned, raw_address):
        result = run_cleaning_prompt(
            extra_instruction="""
Your previous answer was invalid or truncated.

Try again.

The cleaned_raw_address must:
- be only the cleaned address string
- be an exact substring of the original raw_address after removing extra text
- not contain explanations
- not contain ellipses
- not contain invented or malformed words
"""
        )

        cleaned = clean_string(result.get("cleaned_raw_address", ""))
        reason = clean_string(result.get("reason", ""))

    if reason_looks_truncated(reason):
        raise ValueError(f"Cleaning reason appears truncated: {reason!r}")

    if cleaned_address_looks_bad(cleaned, raw_address):
        raise ValueError(
            f"Cleaning step returned invalid cleaned_raw_address: {cleaned!r}"
        )

    return {
        "llm_cleaned_raw_address": cleaned,
        "llm_cleaning_confidence": result.get("confidence", ""),
        "llm_cleaning_reason": reason,
    }


def validate_reference_examples(reference_df: pd.DataFrame) -> None:
    required = {
        "example_id",
        "raw_address",
        "mailability_label",
        "cleaned_address_expected",
        "human_reason",
    }

    missing = sorted(required - set(reference_df.columns))

    if missing:
        raise ValueError(f"reference_examples.csv is missing columns: {missing}")


def make_eval_split(
    reference_df: pd.DataFrame,
    sample_frac: float,
    seed: int,
    limit: int | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 0 < sample_frac < 1:
        raise ValueError("--sample-frac must be between 0 and 1.")

    eval_df = reference_df.sample(frac=sample_frac, random_state=seed).copy()

    if limit is not None:
        eval_df = eval_df.head(limit).copy()

    eval_ids = set(eval_df["example_id"].astype(str))
    rag_df = reference_df[
        ~reference_df["example_id"].astype(str).isin(eval_ids)
    ].copy()

    if eval_df.empty:
        raise RuntimeError("Evaluation sample is empty.")

    if rag_df.empty:
        raise RuntimeError("RAG reference set is empty after holdout split.")

    return eval_df.reset_index(drop=True), rag_df.reset_index(drop=True)


def evaluate_matches(row: dict[str, Any]) -> dict[str, Any]:
    human_label = clean_string(row.get("human_mailability_label", ""))
    llm_label = clean_string(row.get("llm_mailability_label", ""))

    human_review = normalize_bool_string(row.get("human_needs_human_review", ""))
    llm_review = normalize_bool_string(row.get("llm_needs_human_review", ""))

    human_cleaned = normalize_address_for_compare(
        row.get("human_cleaned_address_expected", "")
    )
    llm_cleaned = normalize_address_for_compare(
        row.get("llm_cleaned_raw_address", "")
    )

    label_match = human_label == llm_label
    review_match = human_review == llm_review

    cleaned_match_all_rows = False
    cleaned_match_mailable_rows = ""
    cleaned_match_fixable_only = ""
    missing_too_much_empty_clean_match = ""

    if human_label == "missing_too_much":
        cleaned_match_all_rows = llm_cleaned == ""
        missing_too_much_empty_clean_match = llm_cleaned == ""
    else:
        cleaned_match_all_rows = human_cleaned == llm_cleaned
        cleaned_match_mailable_rows = human_cleaned == llm_cleaned

    if human_label == "fixable":
        cleaned_match_fixable_only = human_cleaned == llm_cleaned

    return {
        "label_match": label_match,
        "review_match": review_match,
        "cleaned_match_all_rows": cleaned_match_all_rows,
        "cleaned_match_mailable_rows": cleaned_match_mailable_rows,
        "cleaned_match_fixable_only": cleaned_match_fixable_only,
        "missing_too_much_empty_clean_match": missing_too_much_empty_clean_match,
    }


def mean_for_boolean_column(df: pd.DataFrame, column: str) -> float | None:
    if column not in df.columns:
        return None

    values = df[column]
    values = values[values != ""]

    if values.empty:
        return None

    return values.astype(bool).mean()


def format_metric(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value:.3f}"


def run_pipeline(
    config_path: str | Path = "config.yaml",
    reference_path: str | Path | None = None,
    output_path: str | Path | None = None,
    sample_frac: float | None = None,
    seed: int | None = None,
    limit: int | None = None,
) -> None:
    config = load_config(project_path(config_path))
    paths = config.get("paths", {})
    retrieval_cfg = config.get("retrieval", {})

    reference_path = reference_path or paths.get(
        "reference_examples",
        "data/mock_reference_examples.csv",
    )

    output_path = output_path or paths.get(
        "evaluation_results",
        "data/mock_evaluation_results.csv",
    )

    top_k = int(retrieval_cfg.get("top_k", 6))
    sample_frac = float(
        sample_frac if sample_frac is not None else retrieval_cfg.get("sample_frac", 0.20)
    )
    seed = int(seed if seed is not None else retrieval_cfg.get("random_seed", 42))

    reference_df = read_csv(reference_path)
    validate_reference_examples(reference_df)

    eval_df, rag_df = make_eval_split(
        reference_df=reference_df,
        sample_frac=sample_frac,
        seed=seed,
        limit=limit,
    )

    client, model = get_client_and_model(config)
    vectorizer, matrix = build_retriever(rag_df)

    output_rows: list[dict[str, Any]] = []

    print(f"Reference examples: {len(reference_df)}")
    print(f"RAG examples:       {len(rag_df)}")
    print(f"Evaluation rows:    {len(eval_df)}")
    print("Phase 1: classifying held-out rows...")

    for _, row in eval_df.iterrows():
        example_id = clean_string(row.get("example_id", ""))
        raw_address = clean_string(row.get("raw_address", ""))
        human_label = normalize_label(row.get("mailability_label", ""))
        human_review = get_needs_human_review(row)
        human_cleaned = clean_string(row.get("cleaned_address_expected", ""))
        human_reason = clean_string(row.get("human_reason", ""))

        output = {
            "example_id": example_id,
            "raw_address": raw_address,
            "human_mailability_label": human_label,
            "human_needs_human_review": human_review,
            "human_cleaned_address_expected": human_cleaned,
            "human_reason": human_reason,
            "llm_mailability_label": "",
            "llm_classification_confidence": "",
            "llm_classification_reason": "",
            "llm_needs_human_review": True,
            "llm_cleaned_raw_address": "",
            "llm_cleaning_confidence": "",
            "llm_cleaning_reason": "",
            "label_match": False,
            "review_match": False,
            "cleaned_match_all_rows": False,
            "cleaned_match_mailable_rows": "",
            "cleaned_match_fixable_only": "",
            "missing_too_much_empty_clean_match": "",
            "llm_error": "",
        }

        try:
            examples = retrieve_examples(
                raw_address=raw_address,
                reference_df=rag_df,
                vectorizer=vectorizer,
                matrix=matrix,
                top_k=top_k,
            )

            classification = classify_raw_address(
                raw_address=raw_address,
                examples=examples,
                client=client,
                model=model,
            )

            output.update(classification)

        except Exception as exc:
            output["llm_mailability_label"] = "missing_too_much"
            output["llm_needs_human_review"] = True
            output["llm_error"] = f"classification_error: {exc}"

        output_rows.append(output)

    print("Phase 2: cleaning rows classified as fixable...")

    for output in output_rows:
        label = output["llm_mailability_label"]
        raw_address = output["raw_address"]

        if label == "valid_as_is":
            output["llm_cleaned_raw_address"] = raw_address
            output["llm_cleaning_confidence"] = ""
            output["llm_cleaning_reason"] = "No cleaning needed; classified as valid_as_is."
            output["llm_needs_human_review"] = False

        elif label == "missing_too_much":
            output["llm_cleaned_raw_address"] = ""
            output["llm_cleaning_confidence"] = ""
            output["llm_cleaning_reason"] = "Not cleaned; classified as missing_too_much."
            output["llm_needs_human_review"] = True

        elif label == "fixable":
            try:
                examples = retrieve_examples(
                    raw_address=raw_address,
                    reference_df=rag_df,
                    vectorizer=vectorizer,
                    matrix=matrix,
                    top_k=top_k,
                )

                cleaning = clean_raw_address(
                    raw_address=raw_address,
                    examples=examples,
                    client=client,
                    model=model,
                )

                output.update(cleaning)
                output["llm_needs_human_review"] = False

            except Exception as exc:
                output["llm_cleaned_raw_address"] = ""
                output["llm_cleaning_confidence"] = ""
                output["llm_cleaning_reason"] = "Cleaning failed; needs human review."
                output["llm_needs_human_review"] = True

                prior_error = clean_string(output.get("llm_error", ""))
                new_error = f"cleaning_error: {exc}"

                output["llm_error"] = (
                    f"{prior_error} | {new_error}"
                    if prior_error
                    else new_error
                )

        output.update(evaluate_matches(output))

    output_df = pd.DataFrame(output_rows)

    for col in OUTPUT_COLUMNS:
        if col not in output_df.columns:
            output_df[col] = ""

    output_df = output_df[OUTPUT_COLUMNS]

    write_csv(output_df, output_path)

    label_accuracy = mean_for_boolean_column(output_df, "label_match")
    review_accuracy = mean_for_boolean_column(output_df, "review_match")
    cleaned_accuracy_all = mean_for_boolean_column(output_df, "cleaned_match_all_rows")
    cleaned_accuracy_mailable = mean_for_boolean_column(output_df, "cleaned_match_mailable_rows")
    cleaned_accuracy_fixable = mean_for_boolean_column(output_df, "cleaned_match_fixable_only")
    missing_empty_rate = mean_for_boolean_column(output_df, "missing_too_much_empty_clean_match")

    print(f"Wrote output to: {project_path(output_path)}")
    print(f"Rows evaluated: {len(output_df)}")
    print(f"Label accuracy:                         {format_metric(label_accuracy)}")
    print(f"Review accuracy:                        {format_metric(review_accuracy)}")
    print(f"Cleaned accuracy, all rows:             {format_metric(cleaned_accuracy_all)}")
    print(f"Cleaned accuracy, mailable rows only:   {format_metric(cleaned_accuracy_mailable)}")
    print(f"Fixable cleaning accuracy only:         {format_metric(cleaned_accuracy_fixable)}")
    print(f"Missing-too-much empty-clean rate:      {format_metric(missing_empty_rate)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate address classification and cleaning using a random holdout "
            "sample from mock_reference_examples.csv."
        )
    )

    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--reference", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--sample-frac", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    run_pipeline(
        config_path=args.config,
        reference_path=args.reference,
        output_path=args.output,
        sample_frac=args.sample_frac,
        seed=args.seed,
        limit=args.limit,
    )
