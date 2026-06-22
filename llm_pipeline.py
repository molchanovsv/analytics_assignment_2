"""CSV -> LLM API -> structured JSON pipeline.

The script is intentionally dependency-free: it uses only the Python standard
library so it can run in a clean exam environment.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import sys
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any


REQUIRED_KEYS = {"dataset", "trends", "anomalies", "data_quality", "next_steps"}


def parse_float(value: str) -> float | None:
    value = value.strip()
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def load_csv(path: Path) -> tuple[str | None, list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as file:
        lines = file.readlines()

    source_comment = None
    if lines and lines[0].lstrip().startswith("#"):
        source_comment = lines[0].strip()
        lines = lines[1:]

    reader = csv.DictReader(lines)
    if not reader.fieldnames:
        raise ValueError("CSV does not contain a header row.")

    rows = [dict(row) for row in reader]
    return source_comment, list(reader.fieldnames), rows


def median(values: list[float]) -> float:
    return float(statistics.median(values))


def describe_numeric_column(rows: list[dict[str, str]], column: str) -> dict[str, Any]:
    values = [parsed for row in rows if (parsed := parse_float(row.get(column, ""))) is not None]
    missing = len(rows) - len(values)
    if not values:
        return {"non_null": 0, "missing": missing}

    return {
        "non_null": len(values),
        "missing": missing,
        "min": round(min(values), 4),
        "max": round(max(values), 4),
        "mean": round(sum(values) / len(values), 4),
        "median": round(median(values), 4),
    }


def parse_date(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d")


def build_series(rows: list[dict[str, str]], column: str) -> list[tuple[str, float]]:
    series: list[tuple[str, float]] = []
    for row in rows:
        value = parse_float(row.get(column, ""))
        if value is not None:
            series.append((row["Date"], value))
    return series


def growth_summary(rows: list[dict[str, str]], columns: list[str]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for column in columns:
        series = build_series(rows, column)
        if len(series) < 2:
            continue

        first_date, first_value = series[0]
        last_date, last_value = series[-1]
        if first_value == 0:
            growth_pct = None
        else:
            growth_pct = round((last_value / first_value - 1) * 100, 1)

        result[column] = {
            "first_date": first_date,
            "first_value": round(first_value, 4),
            "last_date": last_date,
            "last_value": round(last_value, 4),
            "growth_pct": growth_pct,
        }
    return result


def return_anomalies(rows: list[dict[str, str]], columns: list[str], limit: int = 3) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for column in columns:
        series = build_series(rows, column)
        returns: list[dict[str, Any]] = []
        previous: tuple[str, float] | None = None
        for date, value in series:
            if previous is not None and previous[1] != 0:
                returns.append(
                    {
                        "date": date,
                        "return_pct": round((value / previous[1] - 1) * 100, 2),
                        "value": round(value, 4),
                        "previous_date": previous[0],
                        "previous_value": round(previous[1], 4),
                    }
                )
            previous = (date, value)

        if returns:
            sorted_returns = sorted(returns, key=lambda item: item["return_pct"])
            result[column] = {
                "largest_drops": sorted_returns[:limit],
                "largest_jumps": sorted_returns[-limit:],
            }
    return result


def profile_dataset(source_comment: str | None, columns: list[str], rows: list[dict[str, str]]) -> dict[str, Any]:
    if "Date" not in columns:
        raise ValueError("Expected a Date column.")

    numeric_columns = [column for column in columns if column != "Date"]
    dates = [parse_date(row["Date"]) for row in rows if row.get("Date")]
    empty_numeric_rows = sum(
        1 for row in rows if all(not row.get(column, "").strip() for column in numeric_columns)
    )
    non_empty_rows = [row for row in rows if any(row.get(column, "").strip() for column in numeric_columns)]

    return {
        "source_comment": source_comment,
        "row_count": len(rows),
        "column_count": len(columns),
        "columns": columns,
        "date_min": min(dates).date().isoformat() if dates else None,
        "date_max": max(dates).date().isoformat() if dates else None,
        "empty_numeric_rows": empty_numeric_rows,
        "numeric_columns": {
            column: describe_numeric_column(rows, column) for column in numeric_columns
        },
        "growth_from_first_available": growth_summary(rows, numeric_columns),
        "return_anomalies": return_anomalies(rows, numeric_columns),
        "sample_rows": non_empty_rows[:5],
    }


def build_messages(profile: dict[str, Any]) -> list[dict[str, str]]:
    schema_hint = {
        "dataset": {
            "name": "short dataset name",
            "rows": "integer",
            "date_range": "string",
            "short_description": "1-2 sentences",
        },
        "trends": ["3-5 concise trend findings"],
        "anomalies": [
            {
                "asset": "ticker",
                "date": "YYYY-MM-DD",
                "finding": "what happened",
                "possible_explanation": "hypothesis, not a guaranteed cause",
                "needs_manual_check": True,
            }
        ],
        "data_quality": ["missing values, comparability, parsing issues"],
        "next_steps": ["practical checks or charts to build next"],
    }

    system_prompt = (
        "You are a data analyst. Return only valid JSON. Do not include Markdown. "
        "Base conclusions only on the supplied dataset profile. If you infer a cause, "
        "mark it as a hypothesis."
    )
    user_prompt = (
        "Analyze this stock-price CSV profile and produce a structured JSON report.\n\n"
        f"Required JSON shape:\n{json.dumps(schema_hint, ensure_ascii=False, indent=2)}\n\n"
        f"Dataset profile:\n{json.dumps(profile, ensure_ascii=False, indent=2)}"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def call_chat_completions(
    *,
    api_base: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    timeout: int,
) -> dict[str, Any]:
    endpoint = f"{api_base.rstrip('/')}/chat/completions"
    body = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "response_format": {"type": "json_object"},
    }
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        details = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"LLM API HTTP {exc.code}: {details}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not connect to LLM API: {exc}") from exc


def extract_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise
        return json.loads(cleaned[start : end + 1])


def parse_llm_response(raw_response: dict[str, Any]) -> dict[str, Any]:
    try:
        content = raw_response["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("Unexpected LLM API response shape.") from exc

    parsed = extract_json(content)
    missing = REQUIRED_KEYS - set(parsed)
    if missing:
        raise ValueError(f"LLM JSON response is missing required keys: {sorted(missing)}")
    return parsed


def mock_llm_response(profile: dict[str, Any]) -> dict[str, Any]:
    growth = profile["growth_from_first_available"]
    anomalies = profile["return_anomalies"]
    return {
        "dataset": {
            "name": "Stocks.csv",
            "rows": profile["row_count"],
            "date_range": f"{profile['date_min']} - {profile['date_max']}",
            "short_description": (
                "Monthly stock and index price data for large technology companies "
                "and US market indexes."
            ),
        },
        "trends": [
            f"AMZN has the largest growth from first available price: {growth['AMZN']['growth_pct']}%.",
            f"MSFT and AAPL also show very strong long-term growth: {growth['MSFT']['growth_pct']}% and {growth['AAPL']['growth_pct']}%.",
            "XRX is the weakest long-term series in this dataset, with much lower growth than the technology leaders.",
            "Nasdaq grew more than S&P 500 over the full available period, which fits the technology-heavy composition of Nasdaq.",
        ],
        "anomalies": [
            {
                "asset": "AMZN",
                "date": anomalies["AMZN"]["largest_jumps"][-1]["date"],
                "finding": f"Very large monthly jump of {anomalies['AMZN']['largest_jumps'][-1]['return_pct']}%.",
                "possible_explanation": "High volatility of a young public company or adjusted-price effects.",
                "needs_manual_check": True,
            },
            {
                "asset": "^GSPC",
                "date": anomalies["^GSPC"]["largest_drops"][0]["date"],
                "finding": f"Large market drop of {anomalies['^GSPC']['largest_drops'][0]['return_pct']}%.",
                "possible_explanation": "Likely broad market stress; the exact cause needs external validation.",
                "needs_manual_check": True,
            },
            {
                "asset": "AAPL",
                "date": anomalies["AAPL"]["largest_drops"][0]["date"],
                "finding": f"Large monthly drop of {anomalies['AAPL']['largest_drops'][0]['return_pct']}%.",
                "possible_explanation": "Could be market event, company-specific news, or adjusted-price artifact.",
                "needs_manual_check": True,
            },
        ],
        "data_quality": [
            f"There are {profile['empty_numeric_rows']} rows with no numeric prices.",
            "Several assets have shorter histories, so direct full-period comparison is biased.",
            "Prices should be converted to returns or normalized indexes before comparing assets.",
        ],
        "next_steps": [
            "Remove empty numeric rows before return calculations.",
            "Build normalized price charts from a common start date.",
            "Check extreme returns against Yahoo Finance and corporate-action history.",
        ],
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze a CSV file with an LLM API and save JSON output.")
    parser.add_argument("--input", type=Path, default=Path("../data/stocks.csv"), help="Path to CSV input.")
    parser.add_argument("--output", type=Path, default=Path("output/stock_analysis_result.json"), help="Path to JSON output.")
    parser.add_argument("--provider", choices=["openai", "mock"], default="mock", help="Use real API or local mock mode.")
    parser.add_argument("--api-base", default=os.getenv("LLM_API_BASE", "https://api.openai.com/v1"), help="OpenAI-compatible API base URL.")
    parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY"), help="API key. Can also be set via OPENAI_API_KEY or LLM_API_KEY.")
    parser.add_argument("--model", default=os.getenv("LLM_MODEL", "gpt-5-mini"), help="Model name.")
    parser.add_argument("--temperature", type=float, default=0.1, help="LLM temperature.")
    parser.add_argument("--timeout", type=int, default=90, help="HTTP timeout in seconds.")
    parser.add_argument("--save-prompt", type=Path, default=None, help="Optional path for the prompt sent to the LLM.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source_comment, columns, rows = load_csv(args.input)
    profile = profile_dataset(source_comment, columns, rows)
    messages = build_messages(profile)

    if args.save_prompt:
        args.save_prompt.parent.mkdir(parents=True, exist_ok=True)
        args.save_prompt.write_text(json.dumps(messages, ensure_ascii=False, indent=2), encoding="utf-8")

    raw_response: dict[str, Any] | None = None
    if args.provider == "mock":
        parsed_result = mock_llm_response(profile)
    else:
        if not args.api_key:
            print("ERROR: OPENAI_API_KEY or LLM_API_KEY is required for --provider openai.", file=sys.stderr)
            return 2
        raw_response = call_chat_completions(
            api_base=args.api_base,
            api_key=args.api_key,
            model=args.model,
            messages=messages,
            temperature=args.temperature,
            timeout=args.timeout,
        )
        parsed_result = parse_llm_response(raw_response)

    output_payload = {
        "metadata": {},
        "result": parsed_result,
    }
    if raw_response is not None:
        output_payload["raw_response"] = raw_response

    write_json(args.output, output_payload)
    print(f"Saved structured result to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
