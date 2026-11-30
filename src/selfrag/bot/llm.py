import logging
import threading
import time
from collections import deque
from functools import lru_cache
from typing import Any

from google.genai import errors as genai_errors
from langchain_core.callbacks import BaseCallbackHandler
from langchain_google_genai.chat_models import GoogleRateLimitError
from langchain_google_genai import ChatGoogleGenerativeAI
from tenacity import (
    Retrying,
    before_sleep_log,
    retry_if_exception,
    stop_after_attempt,
    wait_random_exponential,
)

from selfrag.core.config import settings

logger = logging.getLogger(__name__)

# 429 rate limit, 500 internal error, 503 overloaded, 504 deadline exceeded
RETRYABLE_CODES = {429, 500, 503, 504}


class CallCounter(BaseCallbackHandler):
    """Counts model calls (every attempt, including retries). Attached to the LLM itself,
    so it also counts calls made from worker threads, which config callbacks would miss."""

    def __init__(self) -> None:
        self.count = 0
        self._lock = threading.Lock()

    def _bump(self, *args: Any, **kwargs: Any) -> None:
        with self._lock:
            self.count += 1

    on_chat_model_start = _bump
    on_llm_start = _bump


call_counter = CallCounter()


@lru_cache(maxsize=1)
def get_llm() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.google_api_key,
        timeout=settings.llm_timeout_s,
        max_retries=settings.llm_max_retries,
        temperature=0,
        callbacks=[call_counter],
    )


def is_rate_limit(exc: BaseException) -> bool:
    return isinstance(exc, GoogleRateLimitError) or (
        isinstance(exc, genai_errors.APIError) and exc.code == 429
    )


class DailyQuotaExceeded(Exception):
    """The daily request quota is used up. Waiting a minute will not help, so callers must not swallow this."""


def is_daily_quota(exc: BaseException) -> bool:
    text = str(exc)
    return is_rate_limit(exc) and ("PerDay" in text or "per day" in text)


def is_transient(exc: BaseException) -> bool:
    if is_daily_quota(exc):
        return False
    if is_rate_limit(exc):
        return True
    return isinstance(exc, genai_errors.APIError) and exc.code in RETRYABLE_CODES


# Free tier allows 15 requests/minute; stay a little under it.
MAX_CALLS_PER_MINUTE = 12
RATE_LIMIT_BACKOFF_S = 62

_slots: deque[float] = deque()
_slots_lock = threading.Lock()
_throttle_waited_s = 0.0


def throttle_waited_s() -> float:
    """Total seconds spent waiting for a rate-limit slot (summed across threads, so an upper bound)."""
    return _throttle_waited_s


def _throttle() -> None:
    """Block until a call is allowed. Safe across threads: each caller reserves a future slot."""
    global _throttle_waited_s
    with _slots_lock:
        now = time.monotonic()
        while _slots and _slots[0] <= now - 60:
            _slots.popleft()
        slot = now if len(_slots) < MAX_CALLS_PER_MINUTE else _slots[-MAX_CALLS_PER_MINUTE] + 60
        slot = max(slot, now)
        _slots.append(slot)
        wait = slot - now
        _throttle_waited_s += wait
    if wait > 0:
        time.sleep(wait)


def _wait(retry_state) -> float:
    if is_rate_limit(retry_state.outcome.exception()):
        return RATE_LIMIT_BACKOFF_S
    return wait_random_exponential(multiplier=1, max=30)(retry_state)


def invoke_with_retry(runnable, inputs: Any, attempts: int = 5):

    def call(x):
        _throttle()
        return runnable.invoke(x)

    retryer = Retrying(
        stop=stop_after_attempt(attempts),
        wait=_wait,
        retry=retry_if_exception(is_transient),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    try:
        return retryer(call, inputs)
    except Exception as exc:
        if is_daily_quota(exc):
            raise DailyQuotaExceeded("Gemini daily quota exhausted; it resets at midnight Pacific time") from exc
        raise
