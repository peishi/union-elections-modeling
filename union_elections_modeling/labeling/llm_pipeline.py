#!/usr/bin/env python3
"""Batch-label unique employers from ``analytical_filings`` with NAICS codes.

Only filings with a non-empty ``unit_description`` (the voting-unit text, or
the petitioned unit from ``sought_unit`` when there was no election) are used,
so every employer has text for the classifier.  Employers are deduplicated and
the next batch is drawn **randomly** from those still missing a label, which
keeps ``--limit`` runs representative instead of always taking the same rows.

By default each employer is classified in **two steps** to keep prompts small:

1. ask for the two most likely 2-digit sectors (20-sector catalog);
2. ask for the two most likely 3-digit subsectors, listing only the subsectors
   that fall under the sectors chosen in step 1.

Both steps use the employer name, filing year, city, state and bargaining unit
description.  The static catalogs come first in each prompt and the employer
details last, so the cacheable prefix is shared across calls (``claude-haiku-5-5``
supports prompt caching; ``gemini-4-argon`` does not).  Pass ``--one-step`` for
the original single-call prompt, or ``--naics2-only`` to stop after the 2-digit
step.  If step 1 returns no 2-digit code (for example a reasoning model spent
its whole output budget before the answer), step 2 is skipped and nothing is
written, so the table never contains 3-digit codes without 2-digit codes.

Results are written incrementally to ``llm_naics_labels`` (one row per
employer, upserted).  By default already-labeled employers are skipped, so the
run is resumable; ``--overwrite`` re-queries and replaces existing rows.  The
old interactive ``naics_labels`` table is dropped.

The starting model is ``gemini-4-argon`` by default; choose another with
``--model`` (``gemini``, ``claude``, ``gpt``, ``muse`` and ``decision`` aliases
work).  Each model has its own default output-token ceiling (2048 for
``gemini-4-argon`` and 8192 for the lighter models, since reasoning models spend
part of the budget on internal reasoning); pass ``--max-tokens`` to override it.
On exhaustion the client switches to the fallback model — ``gpt-6-luna`` by
default — and records the model that produced each row.  Token consumption is
accumulated from the API responses and printed at the end.

``gemini-decision-1`` is a decision model: instead of generating text it scores
the 20-sector catalog and returns a probability for every 2-digit sector.  The
pipeline runs it as a single ``choice`` question against the employer details
(name, filing year, location, unit description) and writes the two highest
sectors as ``naics_2`` (``naics_3`` is left empty).  There is no chat fallback
for this model, and ``--one-step`` / ``--naics2-only`` are ignored.

Usage
-----
    uv run python labeling/llm_pipeline.py --limit 20        # small test run
    uv run python labeling/llm_pipeline.py                    # all employers
    uv run python labeling/llm_pipeline.py --overwrite        # replace labels
    uv run python labeling/llm_pipeline.py --one-step         # single-call mode
    uv run python labeling/llm_pipeline.py --naics2-only      # 2-digit sectors only
    uv run python labeling/llm_pipeline.py --model claude     # start with Haiku
    uv run python labeling/llm_pipeline.py --model gpt        # start with GPT-6 Luna
    uv run python labeling/llm_pipeline.py --model decision   # decision model
    uv run python labeling/llm_pipeline.py --election without # only no-election cases
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Sequence

import duckdb

from llm import (
    CLAUDE_MODEL,
    DEFAULT_BASE_URL,
    DEFAULT_FALLBACK_MODEL,
    DEFAULT_MODEL,
    GEMINI_DECISION,
    GPT6_LUNA,
    LLMClient,
    MUSE_SPARK,
    is_decision_model,
    resolve_model,
)

LOG = logging.getLogger("naics-pipeline")

PROJECT_ROOT = next(
    (parent for parent in Path(__file__).resolve().parents
     if (parent / "pyproject.toml").is_file()),
    Path(__file__).resolve().parents[2],
)
DEFAULT_DB = PROJECT_ROOT / "data" / "union_elections.duckdb"
SECTORS_FILE = Path(__file__).resolve().parent / "static" / "naics_sectors.json"
SUBSECTORS_FILE = Path(__file__).resolve().parent / "naics_subsectors.json"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS "llm_naics_labels" (
    "employer_name"      VARCHAR PRIMARY KEY,
    "naics_2"            VARCHAR,
    "naics_3"            VARCHAR,
    "rationale"          VARCHAR,
    "query_text"         VARCHAR,
    "raw_response"       VARCHAR,
    "model"              VARCHAR,
    "prompt_tokens"      BIGINT,
    "completion_tokens"  BIGINT,
    "total_tokens"       BIGINT,
    "election_id"        BIGINT,
    "voting_unit_id"     BIGINT,
    "unit_description"   VARCHAR,
    "description_source" VARCHAR,
    "created_at"         TIMESTAMP DEFAULT now(),
    "updated_at"         TIMESTAMP DEFAULT now()
)
"""
UPSERT_SQL = """
INSERT OR REPLACE INTO "llm_naics_labels" (
    "employer_name", "naics_2", "naics_3", "rationale", "query_text",
    "raw_response", "model", "prompt_tokens", "completion_tokens",
    "total_tokens", "election_id", "voting_unit_id",
    "unit_description", "description_source", "updated_at"
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, now())
"""


# ---------------------------------------------------------------------------
# Catalog helpers
# ---------------------------------------------------------------------------


def load_catalogs() -> dict[str, Any]:
    with SECTORS_FILE.open(encoding="utf-8") as handle:
        sectors = json.load(handle)["sectors"]
    with SUBSECTORS_FILE.open(encoding="utf-8") as handle:
        subsectors = json.load(handle)["subsectors"]
    return {
        "sector_titles": {str(s["code"]): str(s["title"]) for s in sectors},
        "sectors": sectors,
        "subsector_titles": {str(s["code"]): str(s["title"]) for s in subsectors},
        "subsectors": subsectors,
    }


def _employer_block(employer: dict[str, Any]) -> str:
    location = ", ".join(
        part for part in (employer.get("city"), employer.get("state")) if part
    ) or "unknown"
    year = employer.get("filing_year") or "unknown"
    description = employer.get("unit_description") or "unknown"
    return (
        f"Name: {employer['employer_name']}\n"
        f"Filing year: {year}\n"
        f"Location: {location}\n"
        f"Bargaining unit description: {description}"
    )


def build_step1_prompt(employer: dict[str, Any], catalogs: dict[str, Any]) -> str:
    """First step: choose the two most likely 2-digit sectors."""
    sector_lines = "\n".join(
        f'{s["code"]}: {s["title"]}' for s in catalogs["sectors"]
    )
    return (
        "You are classifying a U.S. employer into the two most likely 2022 "
        "NAICS 2-digit sectors.\n\n"
        "Two-digit sectors (choose from these):\n"
        f"{sector_lines}\n\n"
        "Return ONLY a JSON object with exactly this shape:\n"
        '{"naics_2": [{"code": "<sector>", "probability": <0..1>}, '
        '{"code": "<sector>", "probability": <0..1>}], '
        '"rationale": "<one short sentence>"}\n'
        "The two probabilities must sum to 1. No markdown, no extra text.\n\n"
        "--- Employer ---\n"
        f"{_employer_block(employer)}\n"
    )


def build_step2_prompt(
    employer: dict[str, Any],
    sector_codes: Sequence[str],
    catalogs: dict[str, Any],
) -> str:
    """Second step: choose the two most likely subsectors within the sectors."""
    allowed = [
        s for s in catalogs["subsectors"] if s["sector"] in sector_codes
    ]
    subsector_lines = "\n".join(f'{s["code"]} {s["title"]}' for s in allowed)
    return (
        "You are classifying a U.S. employer into the two most likely 2022 "
        "NAICS 3-digit subsectors.\n\n"
        f"Chosen 2-digit sectors: {', '.join(sector_codes)}\n"
        "Three-digit subsectors to choose from:\n"
        f"{subsector_lines}\n\n"
        "Return ONLY a JSON object with exactly this shape:\n"
        '{"naics_3": [{"code": "<subsector>", "probability": <0..1>}, '
        '{"code": "<subsector>", "probability": <0..1>}], '
        '"rationale": "<one short sentence>"}\n'
        "The two probabilities must sum to 1. No markdown, no extra text.\n\n"
        "--- Employer ---\n"
        f"{_employer_block(employer)}\n"
    )


def build_one_step_prompt(
    employer: dict[str, Any], catalogs: dict[str, Any]
) -> str:
    """Original single-call prompt: both levels at once (for --one-step)."""
    sector_lines = "\n".join(
        f'{s["code"]}: {s["title"]}' for s in catalogs["sectors"]
    )
    subsector_lines = "\n".join(
        f'{s["code"]} {s["title"]} [sector {s["sector"]}]'
        for s in catalogs["subsectors"]
    )
    return (
        "You are classifying a U.S. employer into the North American Industry "
        "Classification System (NAICS 2022).\n\n"
        "Two-digit sectors (choose from these):\n"
        f"{sector_lines}\n\n"
        "Three-digit subsectors (choose from these):\n"
        f"{subsector_lines}\n\n"
        "Give the two most likely 2-digit sectors and the two most likely "
        "3-digit subsectors. Each 3-digit code must be a subsector of one of "
        "your chosen 2-digit sectors.\n\n"
        "Return ONLY a JSON object with exactly this shape:\n"
        '{\n'
        '  "naics_2": [{"code": "<sector>", "probability": <0..1>}, '
        '{"code": "<sector>", "probability": <0..1>}],\n'
        '  "naics_3": [{"code": "<subsector>", "probability": <0..1>}, '
        '{"code": "<subsector>", "probability": <0..1>}],\n'
        '  "rationale": "<one short sentence>"\n'
        '}\n'
        "The two probabilities in each list must sum to 1. No markdown, no "
        "extra text.\n\n"
        "--- Employer ---\n"
        f"{_employer_block(employer)}\n"
    )


def build_decision_questions(catalogs: dict[str, Any]) -> dict[str, Any]:
    """Decision-model question set: pick one 2-digit sector from the catalog.

    The decision model returns a probability for *every* option, so the
    pipeline takes the two highest as ``naics_2``.
    """
    return {
        "sector": {
            "type": "choice",
            "instructions": (
                "Which 2022 NAICS 2-digit sector best describes this employer? "
                "Use the employer name, location, filing year and bargaining "
                "unit description."
            ),
            "criteria": dict(catalogs["sector_titles"]),
        }
    }


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------


def _parse_probability(value: Any) -> float | None:
    if value is None:
        return None
    try:
        probability = float(value)
    except (TypeError, ValueError):
        return None
    if 1.0 < probability <= 100.0:
        probability = probability / 100.0
    return max(0.0, min(1.0, probability))


def _normalise_level(
    items: Any, titles: dict[str, str]
) -> list[dict[str, Any]]:
    if isinstance(items, dict):
        items = [items]
    if not isinstance(items, list):
        return []
    seen: dict[str, dict[str, Any]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        code = str(item.get("code", "")).strip()
        if code not in titles:
            continue
        candidate = {
            "code": code,
            "title": titles[code],
            "probability": _parse_probability(item.get("probability")),
        }
        if code not in seen:
            seen[code] = candidate
    ranked = sorted(
        seen.values(),
        key=lambda c: c["probability"] if c["probability"] is not None else -1.0,
        reverse=True,
    )
    return ranked[:2]


def parse_response(
    content: str, catalogs: dict[str, Any]
) -> tuple[list[dict], list[dict], str]:
    text = content.strip()
    text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    payload: dict[str, Any] = {}
    if start != -1 and end > start:
        try:
            payload = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            payload = {}
    naics_2 = _normalise_level(payload.get("naics_2"), catalogs["sector_titles"])
    naics_3 = _normalise_level(
        payload.get("naics_3"), catalogs["subsector_titles"]
    )
    rationale = str(payload.get("rationale", "")).strip()
    return naics_2, naics_3, rationale


# ---------------------------------------------------------------------------
# Database access
# ---------------------------------------------------------------------------


class LabelWriter:
    """Serialises DuckDB writes from worker threads."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path).expanduser()
        if not self.db_path.exists():
            raise SystemExit(f"Database not found: {self.db_path}")
        self._lock = threading.Lock()
        self._connection = duckdb.connect(str(self.db_path))
        with self._lock:
            self._connection.execute(SCHEMA_SQL)
            self._migrate()

    def _migrate(self) -> None:
        """Bring an older labels table up to the current schema."""
        columns = {
            row[0]
            for row in self._connection.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_name = 'llm_naics_labels'"
            ).fetchall()
        }
        if "unit_description" not in columns and (
            "voting_unit_description" in columns
        ):
            self._connection.execute(
                'ALTER TABLE "llm_naics_labels" '
                'RENAME COLUMN "voting_unit_description" TO "unit_description"'
            )
            columns.discard("voting_unit_description")
            columns.add("unit_description")
        if "description_source" not in columns:
            self._connection.execute(
                'ALTER TABLE "llm_naics_labels" '
                'ADD COLUMN "description_source" VARCHAR'
            )

    def upsert(self, row: Sequence[Any]) -> None:
        with self._lock:
            self._connection.execute(UPSERT_SQL, list(row))

    def close(self) -> None:
        with self._lock:
            self._connection.close()


EMPLOYERS_SQL = """
WITH picked AS (
    SELECT
        a."employer_name",
        a."city",
        a."state",
        EXTRACT(YEAR FROM a."date_filed") AS "filing_year",
        a."unit_description",
        a."description_source",
        a."case_number",
        a."election_id",
        a."voting_unit_id"
    FROM "analytical_filings" a
    WHERE a."employer_name" IS NOT NULL
      AND a."unit_description" IS NOT NULL
      AND trim(a."unit_description") <> ''
      {election_filter}
      {label_filter}
    QUALIFY row_number() OVER (
        PARTITION BY a."employer_name"
        ORDER BY (a."description_source" = 'voting_unit') DESC,
                 (a."unit_description" IS NOT NULL) DESC,
                 a."date_filed" DESC NULLS LAST,
                 a."case_number"
    ) = 1
)
SELECT "employer_name", "city", "state", "filing_year",
       "unit_description", "description_source", "case_number",
       "election_id", "voting_unit_id"
FROM picked
ORDER BY random()
{limit_clause}
"""


def fetch_employers(
    db_path: Path, overwrite: bool, limit: int | None, election: str = "all"
) -> list[dict[str, Any]]:
    election_filter = {
        "all": "",
        "with": 'AND a."has_election"',
        "without": 'AND NOT a."has_election"',
    }.get(election, "")
    connection = duckdb.connect(str(db_path), read_only=True)
    try:
        has_labels = bool(
            connection.execute(
                "SELECT count(*) FROM duckdb_tables() "
                "WHERE table_name = 'llm_naics_labels'"
            ).fetchone()[0]
        )
        label_filter = (
            ""
            if overwrite or not has_labels
            else (
                'AND NOT EXISTS (\n'
                '    SELECT 1 FROM "llm_naics_labels" l\n'
                '    WHERE l."employer_name" = a."employer_name"\n'
                ')'
            )
        )
        sql = EMPLOYERS_SQL.format(
            election_filter=election_filter,
            label_filter=label_filter,
            limit_clause="LIMIT ?" if limit is not None else "",
        )
        params: list[Any] = [] if limit is None else [limit]
        rows = connection.execute(sql, params).fetchall()
    finally:
        connection.close()

    return [
        {
            "employer_name": row[0],
            "city": row[1],
            "state": row[2],
            "filing_year": row[3],
            "unit_description": row[4],
            "description_source": row[5],
            "case_number": row[6],
            "election_id": row[7],
            "voting_unit_id": row[8],
        }
        for row in rows
    ]


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------


def _is_fatal(exc: Exception) -> bool:
    message = str(exc).lower()
    return any(
        word in message
        for word in ("exhaust", "quota", "usage limit", "insufficient", "http 429", "http 402")
    )


def _record(
    writer: LabelWriter,
    employer: dict[str, Any],
    naics_2: list[dict],
    naics_3: list[dict],
    rationale: str,
    query_text: str,
    raw_response: str,
    model: str,
    usage: dict[str, int],
) -> None:
    writer.upsert(
        (
            employer["employer_name"],
            json.dumps(naics_2),
            json.dumps(naics_3),
            rationale,
            query_text,
            raw_response,
            model,
            usage.get("prompt_tokens", 0),
            usage.get("completion_tokens", 0),
            usage.get("total_tokens", 0),
            employer["election_id"],
            employer["voting_unit_id"],
            employer["unit_description"],
            employer["description_source"],
        )
    )


def _sum_usage(*usages: dict[str, int]) -> dict[str, int]:
    total = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    for usage in usages:
        for key in total:
            total[key] += int(usage.get(key, 0))
    return total


def process_one(
    client: LLMClient,
    writer: LabelWriter,
    employer: dict[str, Any],
    catalogs: dict[str, Any],
    max_tokens: int | None,
    stop_event: threading.Event,
    one_step: bool,
    naics2_only: bool = False,
    decision: bool = False,
) -> dict[str, Any] | None:
    if stop_event.is_set():
        return None
    parsed = False
    try:
        if decision:
            state = _employer_block(employer)
            questions = build_decision_questions(catalogs)
            result = client.decision(state, questions)
            answer = result.answers.get("sector") or {}
            probabilities = answer.get("probabilities") or {}
            ranked = sorted(
                probabilities.items(),
                key=lambda kv: (
                    kv[1] if isinstance(kv[1], (int, float)) else -1.0
                ),
                reverse=True,
            )
            naics_2 = [
                {
                    "code": code,
                    "title": catalogs["sector_titles"][code],
                    "probability": _parse_probability(probability),
                }
                for code, probability in ranked[:2]
                if code in catalogs["sector_titles"]
            ]
            if not naics_2:
                # No usable answer: leave the employer unlabeled for a retry.
                return {
                    "employer": employer["employer_name"],
                    "model": result.model,
                    "usage": result.usage,
                    "parsed": False,
                    "blank_step1": True,
                }
            query_text = json.dumps(
                {"state": state, "questions": questions}, ensure_ascii=False
            )
            raw_response = json.dumps(result.raw, ensure_ascii=False)
            _record(
                writer, employer, naics_2, [], "", query_text,
                raw_response, result.model, result.usage,
            )
            model = result.model
            usage = result.usage
            parsed = True
        elif naics2_only:
            prompt = build_step1_prompt(employer, catalogs)
            result = client.chat(
                [{"role": "user", "content": prompt}], max_tokens=max_tokens
            )
            naics_2, _, rationale = parse_response(result.content, catalogs)
            if not naics_2:
                # Step 1 returned no 2-digit code: leave the employer unlabeled.
                return {
                    "employer": employer["employer_name"],
                    "model": result.model,
                    "usage": result.usage,
                    "parsed": False,
                    "blank_step1": True,
                }
            _record(
                writer, employer, naics_2, [], rationale, prompt,
                result.content, result.model, result.usage,
            )
            model = result.model
            usage = result.usage
            parsed = True
        elif one_step:
            prompt = build_one_step_prompt(employer, catalogs)
            result = client.chat(
                [{"role": "user", "content": prompt}], max_tokens=max_tokens
            )
            naics_2, naics_3, rationale = parse_response(result.content, catalogs)
            _record(
                writer, employer, naics_2, naics_3, rationale, prompt,
                result.content, result.model, result.usage,
            )
            model = result.model
            usage = result.usage
            parsed = bool(naics_2 and naics_3)
        else:
            step1_prompt = build_step1_prompt(employer, catalogs)
            step1 = client.chat(
                [{"role": "user", "content": step1_prompt}],
                max_tokens=max_tokens,
            )
            naics_2, _, rationale_1 = parse_response(step1.content, catalogs)
            if not naics_2:
                # Step 1 returned no 2-digit code: don't run step 2 and don't
                # write a half-label (3-digit codes without 2-digit codes).
                # Leaving the employer unlabeled lets a later run retry it.
                return {
                    "employer": employer["employer_name"],
                    "model": step1.model,
                    "usage": step1.usage,
                    "parsed": False,
                    "blank_step1": True,
                }
            sector_codes = [c["code"] for c in naics_2][:2]
            step2_prompt = build_step2_prompt(employer, sector_codes, catalogs)
            step2 = client.chat(
                [{"role": "user", "content": step2_prompt}],
                max_tokens=max_tokens,
            )
            _, naics_3, rationale_2 = parse_response(step2.content, catalogs)
            usage = _sum_usage(step1.usage, step2.usage)
            model = (
                step2.model
                if step1.model == step2.model
                else f"{step1.model} -> {step2.model}"
            )
            rationale = " | ".join(x for x in (rationale_1, rationale_2) if x)
            query_text = f"STEP 1:\n{step1_prompt}\n\nSTEP 2:\n{step2_prompt}"
            raw_response = json.dumps(
                {"step1": step1.content, "step2": step2.content}
            )
            _record(
                writer, employer, naics_2, naics_3, rationale, query_text,
                raw_response, model, usage,
            )
            parsed = bool(naics_2 and naics_3)
    except Exception as exc:  # noqa: BLE001 - logged and counted
        LOG.error("failed for %s: %s", employer["employer_name"], exc)
        if _is_fatal(exc) and (client.fallback_active or not client.fallback_model):
            stop_event.set()
        return None

    return {
        "employer": employer["employer_name"],
        "model": model,
        "usage": usage,
        "parsed": parsed,
    }


# ---------------------------------------------------------------------------
# CLI / main
# ---------------------------------------------------------------------------


def _model_arg(name: str) -> str:
    """argparse adapter so a bad alias shows a useful error."""
    try:
        return resolve_model(name)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch-label employers with NAICS 2- and 3-digit codes.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--limit", type=int, default=None, help="process at most N employers")
    parser.add_argument(
        "--election",
        choices=("all", "with", "without"),
        default="all",
        help=(
            "label filings with an election ('with'), without one ('without'), "
            "or both ('all')"
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="re-query and replace existing labels",
    )
    parser.add_argument(
        "--one-step",
        action="store_true",
        help="use a single call with both catalogs instead of two steps",
    )
    parser.add_argument(
        "--naics2-only",
        action="store_true",
        help="classify 2-digit sectors only, skip 3-digit subsectors",
    )
    parser.add_argument("--workers", type=int, default=4, help="concurrent LLM requests")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        type=_model_arg,
        metavar="NAME",
        help=(
            f"model to start with: {DEFAULT_MODEL}, {GPT6_LUNA}, "
            f"{CLAUDE_MODEL}, {MUSE_SPARK} or {GEMINI_DECISION} "
            "(aliases: gemini, gpt, claude, muse, decision)"
        ),
    )
    parser.add_argument(
        "--fallback-model",
        default=argparse.SUPPRESS,
        type=_model_arg,
        metavar="NAME",
        help=(
            "model used if the starting model is exhausted "
            f"(default: {DEFAULT_FALLBACK_MODEL}; {DEFAULT_MODEL} when "
            f"starting on {DEFAULT_FALLBACK_MODEL})"
        ),
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="override the per-model default max output tokens",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="enable debug logging"
    )
    args = parser.parse_args(argv)
    if args.one_step and args.naics2_only:
        parser.error("--one-step and --naics2-only cannot be used together")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(message)s",
    )

    catalogs = load_catalogs()
    employers = fetch_employers(
        args.db, args.overwrite, args.limit, election=args.election
    )
    if not employers:
        LOG.info("No employers to label (use --overwrite to re-query).")
        return 0
    decision = is_decision_model(args.model)
    if decision:
        mode = "decision"
    elif args.naics2_only:
        mode = "naics2-only"
    elif args.one_step:
        mode = "one-step"
    else:
        mode = "two-step"
    if decision:
        fallback_model = ""
    else:
        fallback_model = getattr(args, "fallback_model", None) or (
            DEFAULT_FALLBACK_MODEL if args.model != DEFAULT_FALLBACK_MODEL else DEFAULT_MODEL
        )
        if fallback_model == args.model:
            fallback_model = (
                DEFAULT_MODEL if args.model != DEFAULT_MODEL else DEFAULT_FALLBACK_MODEL
            )
    LOG.info(
        "Labeling %s employers (%s) with %s workers; model=%s fallback=%s",
        len(employers),
        mode,
        args.workers,
        args.model,
        fallback_model or "none",
    )

    client = LLMClient(
        model=args.model,
        fallback_model=fallback_model,
        base_url=args.base_url,
    )
    writer = LabelWriter(args.db)
    stop_event = threading.Event()
    counter = {"done": 0, "parsed": 0, "failed": 0, "blank_step1": 0}
    counter_lock = threading.Lock()

    def work(employer: dict[str, Any]) -> None:
        outcome = process_one(
            client, writer, employer, catalogs, args.max_tokens, stop_event,
            args.one_step, args.naics2_only, decision,
        )
        with counter_lock:
            counter["done"] += 1
            if outcome is None:
                counter["failed"] += 1
            elif outcome.get("blank_step1"):
                counter["blank_step1"] += 1
            elif outcome["parsed"]:
                counter["parsed"] += 1
            done = counter["done"]
        if done % 25 == 0 or done == len(employers):
            LOG.info("progress: %s/%s", done, len(employers))

    try:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
            futures = [executor.submit(work, employer) for employer in employers]
            for future in as_completed(futures):
                future.result()
    finally:
        writer.close()

    totals = client.total_usage()
    print("\n=== NAICS labeling run summary ===")
    print(f"Mode: {mode}")
    print(f"Employers processed: {counter['done']}")
    print(f"  parsed successfully: {counter['parsed']}")
    print(f"  failed: {counter['failed']}")
    print(f"  skipped (blank 2-digit step): {counter['blank_step1']}")
    print(f"API calls: {client.calls}")
    print(
        f"Token consumption: prompt={totals['prompt_tokens']:,} "
        f"completion={totals['completion_tokens']:,} "
        f"total={totals['total_tokens']:,}"
    )
    for model, bucket in sorted(client.usage_totals.items()):
        print(
            f"  {model}: prompt={bucket['prompt_tokens']:,} "
            f"completion={bucket['completion_tokens']:,} "
            f"total={bucket['total_tokens']:,}"
        )
    if stop_event.is_set():
        print("Run stopped early because the API appears exhausted.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
