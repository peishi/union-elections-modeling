"""Minimal OpenCode Go chat-completions client (OpenAI-compatible).

Used by the interactive UI and the batch labeling pipeline.  The Go lane
requires an ``x-opencode-session`` header and a browser-like ``User-Agent``;
it serves the primary and fallback models over ``/chat/completions``.

When a request fails transiently (HTTP 429 rate limits, 5xx errors or network
errors) both the chat and decision paths retry up to 3 times with exponential
backoff (2s, 8s, 30s base, jittered 0.5–1.0× and capped at 30s; a
``Retry-After`` header takes precedence).
On ``chat()`` a rate limit that persists through the retries, or a quota-style
error, switches to ``fallback_model`` for the rest of the run; a persistent
failure on the fallback model raises.  The client records which model produced
each result.
"""

from __future__ import annotations

import json
import logging
import os
import random
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

LOG = logging.getLogger("naics-llm")

PROJECT_ROOT = next(
    (parent for parent in Path(__file__).resolve().parents
     if (parent / "pyproject.toml").is_file()),
    Path(__file__).resolve().parents[2],
)
DEFAULT_BASE_URL = "https://opencode.ai/zen/go/v1"
DEFAULT_MODEL = "gemini-4-argon"
CLAUDE_MODEL = "claude-haiku-5-5"
GPT6_LUNA = "gpt-6-luna"
MUSE_SPARK = "muse-spark-1.3-contributor"
GEMINI_DECISION = "gemini-decision-1"
DEFAULT_FALLBACK_MODEL = GPT6_LUNA

# Decision models score fixed options instead of generating text, so they live on
# the System One decisions endpoint rather than /chat/completions.  They need no
# ``x-opencode-session`` header and bill input tokens only.
DECISIONS_BASE_URL = "https://opencode.ai/inference/go/systemone/v1/systemone"

# Friendly aliases accepted anywhere a model name is passed.  All models are
# served by the same OpenAI-compatible endpoint, so they differ only by name.
MODEL_ALIASES = {
    "gemini": DEFAULT_MODEL,
    "gemini-4": DEFAULT_MODEL,
    DEFAULT_MODEL: DEFAULT_MODEL,
    "claude": CLAUDE_MODEL,
    "haiku": CLAUDE_MODEL,
    "claude-haiku": CLAUDE_MODEL,
    CLAUDE_MODEL: CLAUDE_MODEL,
    "gpt": GPT6_LUNA,
    "gpt-6": GPT6_LUNA,
    "luna": GPT6_LUNA,
    GPT6_LUNA: GPT6_LUNA,
    "muse": MUSE_SPARK,
    "muse-spark": MUSE_SPARK,
    "muse-spark-1.3": MUSE_SPARK,
    "spark": MUSE_SPARK,
    MUSE_SPARK: MUSE_SPARK,
    "gemini-decision": GEMINI_DECISION,
    "gemini-decision-1": GEMINI_DECISION,
    "gemini-1-decision": GEMINI_DECISION,
    "decision": GEMINI_DECISION,
    "gdec": GEMINI_DECISION,
    GEMINI_DECISION: GEMINI_DECISION,
}

# Per-model default max output tokens.  Reasoning models (muse-spark, gpt-6-luna)
# spend tokens on internal chain-of-thought before the visible answer, and the
# budget covers both, so they get a larger ceiling than the plain models.
DEFAULT_MAX_TOKENS = 2048
MODEL_MAX_TOKENS = {
    DEFAULT_MODEL: 2048,   # gemini-4-argon
    CLAUDE_MODEL: 8192,    # claude-haiku-5-5
    GPT6_LUNA: 8192,       # gpt-6-luna
    MUSE_SPARK: 8192,      # muse-spark-1.3-contributor
}


def max_tokens_for(model: str) -> int:
    """Return the default max output tokens for ``model``."""
    return MODEL_MAX_TOKENS.get(model, DEFAULT_MAX_TOKENS)


def resolve_model(name: str) -> str:
    """Map a model alias (``gemini``, ``claude``, ...) to its full model ID."""
    key = str(name).strip().lower()
    try:
        return MODEL_ALIASES[key]
    except KeyError:
        known = ", ".join(sorted({*MODEL_ALIASES.values()}))
        aliases = ", ".join(
            sorted(alias for alias in MODEL_ALIASES if alias not in MODEL_ALIASES.values())
        )
        raise ValueError(
            f"unknown model {name!r}; choose one of: {known} (aliases: {aliases})"
        ) from None


def is_decision_model(model: str) -> bool:
    """Return True when ``model`` is a decision model (no text generation)."""
    return resolve_model(model) == GEMINI_DECISION


BROWSER_UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"
)

RETRYABLE_STATUS = {408, 425, 500, 502, 503, 504}
RATE_LIMIT_STATUS = {429}
# Quota/billing errors will not resolve by waiting, so they are terminal for
# the active model (chat() switches to its fallback; decision() raises).
EXHAUSTED_STATUS = {402, 403}
EXHAUSTED_WORDS = (
    "exhaust",
    "quota",
    "usage limit",
    "insufficient",
    "out of credit",
)
DEFAULT_RETRIES = 3          # retries after the first attempt (4 calls total)
RETRY_BACKOFF_CAP = 30.0     # seconds

def _retry_delay(attempt: int, exc: Exception | None = None) -> float:
    """Exponential backoff with equal jitter, capped at 30s.

    Base schedule is 2s, 8s, 30s (``min(2 * 4**(attempt-1), cap)``), multiplied
    by a random 0.5–1.0 jitter so concurrent workers do not retry in lockstep.
    A server ``Retry-After`` header takes precedence and is used as-is.
    """
    base = min(2.0 * 4.0 ** (attempt - 1), RETRY_BACKOFF_CAP)
    delay = base * random.uniform(0.5, 1.0)
    headers = getattr(exc, "headers", None)
    if headers is not None:
        raw = headers.get("Retry-After")
        if raw is not None:
            try:
                parsed = float(str(raw).strip())
            except ValueError:
                parsed = None
                try:
                    from email.utils import parsedate_to_datetime

                    retry_at = parsedate_to_datetime(str(raw))
                    parsed = retry_at.timestamp() - time.time()
                except (TypeError, ValueError, OverflowError):
                    pass
            if parsed is not None:
                delay = min(max(0.0, parsed), RETRY_BACKOFF_CAP)
    return delay


def load_dotenv(path: Path = PROJECT_ROOT / ".env") -> None:
    """Load simple KEY=VALUE pairs from ``.env`` without extra dependencies."""
    if not path.exists():
        return
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'").strip('"'))


def api_key() -> str | None:
    return os.environ.get("OPENCODE_GO_API") or os.environ.get("OPENCODE_API_KEY")


@dataclass
class ChatResult:
    content: str
    model: str
    usage: dict[str, int]
    raw: dict[str, Any]


@dataclass
class DecisionResult:
    model: str
    answers: dict[str, Any]
    usage: dict[str, int]
    raw: dict[str, Any]


def _extract_usage(usage: dict[str, Any] | None) -> dict[str, int]:
    usage = usage or {}
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    total = usage.get("total_tokens")
    if prompt is None:
        prompt = usage.get("input_tokens")
    if completion is None:
        completion = usage.get("output_tokens")
    opencode_tokens = (usage.get("opencode") or {}).get("tokens") or {}
    if prompt is None:
        prompt = opencode_tokens.get("input", 0)
    if completion is None:
        completion = opencode_tokens.get("output", 0)
    prompt = int(prompt or 0)
    completion = int(completion or 0)
    total = int(total if total is not None else prompt + completion)
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
    }


class LLMClient:
    """Thread-safe LLM client with retries and chat-model fallback."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        fallback_model: str = DEFAULT_FALLBACK_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        key: str | None = None,
        timeout: float = 90.0,
        retries: int = DEFAULT_RETRIES,
        session: str = "naics-pipeline",
        decisions_url: str = DECISIONS_BASE_URL,
    ) -> None:
        load_dotenv()
        self.key = key or api_key()
        if not self.key:
            raise RuntimeError(
                "OPENCODE_GO_API is not set (add it to .env or the environment)"
            )
        self.base_url = base_url.rstrip("/")
        self.model = model
        if fallback_model and fallback_model == model:
            LOG.warning(
                "fallback model equals the starting model (%s); fallback disabled",
                model,
            )
            fallback_model = ""
        self.fallback_model = fallback_model
        self.active_model = model
        self.fallback_active = False
        self.timeout = timeout
        self.retries = max(0, retries)
        self.session = session
        self.decisions_url = decisions_url
        self._lock = threading.Lock()
        self.usage_totals: dict[str, dict[str, int]] = {}
        self.calls = 0

    # -- internals ---------------------------------------------------------

    @staticmethod
    def _is_exhausted(status: int, detail: str) -> bool:
        if status in EXHAUSTED_STATUS:
            return True
        lowered = detail.lower()
        return any(word in lowered for word in EXHAUSTED_WORDS)

    def _switch_to_fallback(self) -> bool:
        with self._lock:
            if self.fallback_active or not self.fallback_model:
                return False
            LOG.warning(
                "model %s unavailable (exhausted or rate-limited); "
                "switching to fallback %s",
                self.active_model,
                self.fallback_model,
            )
            self.active_model = self.fallback_model
            self.fallback_active = True
            return True

    def _post(self, model: str, messages: Sequence[dict], max_tokens: int) -> dict:
        payload = {
            "model": model,
            "messages": list(messages),
            "max_tokens": max_tokens,
        }
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.key}",
                "Content-Type": "application/json",
                "User-Agent": BROWSER_UA,
                "x-opencode-session": self.session,
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def _record(self, model: str, usage: dict[str, int]) -> None:
        with self._lock:
            self.calls += 1
            bucket = self.usage_totals.setdefault(
                model,
                {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            )
            for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
                bucket[name] += int(usage.get(name, 0))

    # -- public ------------------------------------------------------------

    def chat(
        self, messages: Sequence[dict], max_tokens: int | None = None
    ) -> ChatResult:
        last_error: Exception | None = None
        attempts_on_model = 0
        while True:
            model = self.active_model
            limit = max_tokens if max_tokens is not None else max_tokens_for(model)
            attempts_on_model += 1
            try:
                body = self._post(model, messages, limit)
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")[:500]
                last_error = RuntimeError(f"HTTP {exc.code}: {detail}")
                if self._is_exhausted(exc.code, detail):
                    if self._switch_to_fallback():
                        attempts_on_model = 0
                        continue
                    raise last_error from exc
                transient = (
                    exc.code in RATE_LIMIT_STATUS or exc.code in RETRYABLE_STATUS
                )
                if transient and attempts_on_model <= self.retries:
                    delay = _retry_delay(attempts_on_model, exc)
                    LOG.warning(
                        "HTTP %s from %s; retrying in %.1fs (retry %d/%d)",
                        exc.code, model, delay, attempts_on_model, self.retries,
                    )
                    time.sleep(delay)
                    continue
                if transient and self._switch_to_fallback():
                    attempts_on_model = 0
                    continue
                raise last_error from exc
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
                last_error = exc
                if attempts_on_model <= self.retries:
                    delay = _retry_delay(attempts_on_model)
                    LOG.warning(
                        "request to %s failed (%s); retrying in %.1fs (retry %d/%d)",
                        model, exc, delay, attempts_on_model, self.retries,
                    )
                    time.sleep(delay)
                    continue
                if self._switch_to_fallback():
                    attempts_on_model = 0
                    continue
                raise RuntimeError(f"request failed: {exc}") from exc
            usage = _extract_usage(body.get("usage"))
            self._record(model, usage)
            message = body["choices"][0]["message"]
            return ChatResult(
                content=message.get("content") or "",
                model=model,
                usage=usage,
                raw=body,
            )

    def _post_decision(self, payload: dict[str, Any]) -> dict:
        request = urllib.request.Request(
            self.decisions_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.key}",
                "Content-Type": "application/json",
                "User-Agent": BROWSER_UA,
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def decision(
        self, state: str, questions: dict[str, Any]
    ) -> DecisionResult:
        """Ask typed questions about ``state`` via the decisions endpoint.

        Decision models score fixed options instead of generating text, so
        there is no chat-completion fallback; transient errors (including rate
        limits) are retried with exponential backoff and anything terminal is
        re-raised.
        """
        payload = {
            "model": self.active_model,
            "state": state,
            "questions": questions,
        }
        last_error: Exception | None = None
        attempts = 0
        while True:
            attempts += 1
            try:
                body = self._post_decision(payload)
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")[:500]
                last_error = RuntimeError(f"HTTP {exc.code}: {detail}")
                if self._is_exhausted(exc.code, detail):
                    raise last_error from exc
                transient = (
                    exc.code in RATE_LIMIT_STATUS or exc.code in RETRYABLE_STATUS
                )
                if transient and attempts <= self.retries:
                    delay = _retry_delay(attempts, exc)
                    LOG.warning(
                        "HTTP %s from %s; retrying in %.1fs (retry %d/%d)",
                        exc.code, self.active_model, delay, attempts, self.retries,
                    )
                    time.sleep(delay)
                    continue
                raise last_error from exc
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
                last_error = exc
                if attempts <= self.retries:
                    delay = _retry_delay(attempts)
                    LOG.warning(
                        "request to %s failed (%s); retrying in %.1fs (retry %d/%d)",
                        self.active_model, exc, delay, attempts, self.retries,
                    )
                    time.sleep(delay)
                    continue
                raise RuntimeError(f"request failed: {exc}") from exc
            usage = _extract_usage(body.get("usage"))
            self._record(self.active_model, usage)
            return DecisionResult(
                model=self.active_model,
                answers=body.get("answers") or {},
                usage=usage,
                raw=body,
            )

    def total_usage(self) -> dict[str, int]:
        with self._lock:
            totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            for bucket in self.usage_totals.values():
                for name in totals:
                    totals[name] += bucket[name]
            return totals
