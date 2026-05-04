# file: scripts/common.py

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from openai import OpenAI


PROJECT_ROOT = Path(__file__).resolve().parents[1]


REQUIRED_REFERENCE_COLUMNS = [
    "example_id",
    "site_id",
    "site_name",
    "raw_address",
    "city",
    "state",
    "zip",
    "mailability_label",
    "cleaned_address_expected",
    "issue_type",
    "needs_human_review",
    "human_reason",
]

REQUIRED_INCOMING_COLUMNS = [
    "row_id",
    "site_id",
    "site_name",
    "raw_address",
    "city",
    "state",
    "zip",
]

ALLOWED_LABELS = {"valid_as_is", "fixable", "missing_too_much"}

MOCK_API_KEYS = {
    "",
    "REPLACE_WITH_YOUR_API_KEY",
    "PASTE_YOUR_API_KEY_HERE",
    "mock-api-key",
    "your_api_key",
    "YOUR_API_KEY",
    "api-key-here",
}


def load_config(config_path: str | Path = "config.yaml") -> dict[str, Any]:
    path = Path(config_path)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise RuntimeError(f"Config file did not load as a dictionary: {path}")

    return config


def project_path(relative_path: str | Path) -> Path:
    path = Path(relative_path)

    if path.is_absolute():
        return path

    return PROJECT_ROOT / path


def read_csv(path: str | Path) -> pd.DataFrame:
    full_path = project_path(path)

    if not full_path.exists():
        raise FileNotFoundError(f"CSV file not found: {full_path}")

    return pd.read_csv(full_path, dtype=str, encoding="utf-8-sig").fillna("")


def write_csv(df: pd.DataFrame, path: str | Path) -> None:
    out_path = project_path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # UTF-8 with BOM for Excel compatibility.
    df.to_csv(out_path, index=False, encoding="utf-8-sig")


def require_columns(df: pd.DataFrame, required: list[str], name: str) -> None:
    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def get_client_and_model(config: dict[str, Any]) -> tuple[OpenAI, str]:
    """
    Create the OpenAI-compatible client using values directly from config.yaml.

    Expected config.yaml:

    ai_server:
      base_url: "https://api.openai.com/v1"
      api_key: "REPLACE_WITH_YOUR_API_KEY"
      default_model: "oss-120b"
    """
    server_cfg = config.get("ai_server", {})

    base_url = server_cfg.get("base_url", "").strip()
    api_key = server_cfg.get("api_key", "").strip()
    model = server_cfg.get("default_model", "").strip()

    if not base_url:
        raise RuntimeError("Missing ai_server.base_url in config.yaml.")

    if not api_key or api_key in MOCK_API_KEYS:
        raise RuntimeError(
            "Missing real ai_server.api_key in config.yaml. "
            "Replace the mock value before running locally."
        )

    if not model:
        raise RuntimeError("Missing ai_server.default_model in config.yaml.")

    client = OpenAI(
        base_url=base_url,
        api_key=api_key,
    )

    return client, model


def extract_json_object(text: str) -> dict[str, Any]:
    """
    Parse a JSON object from a model response.

    Handles:
    - clean JSON
    - JSON inside markdown fences
    - brief accidental prose around JSON
    """
    if not isinstance(text, str):
        raise ValueError("Model response was not a string.")

    text = text.strip()

    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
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


def normalize_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value

    if value is None:
        return False

    return str(value).strip().lower() in {"true", "1", "yes", "y"}