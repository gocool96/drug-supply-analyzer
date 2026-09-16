"""Shared HTTP plumbing for both source APIs.

One client class rather than two: the DPD and the recalls API have the same
operational needs (identify yourself, retry transient failures, do not hammer a
free public service), so the policy lives in exactly one place.
"""

from __future__ import annotations

import json
import logging
import tempfile
import time
from typing import Any, Dict, Optional

import requests

import config

log = logging.getLogger(__name__)

# Retry these: 429 is rate limiting and 5xx is the server having a bad moment.
# Everything else in the 4xx range is our bug and retrying just wastes calls.
RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})

# Read size for streamed bodies. 64 KiB is a good tradeoff between syscall
# count and peak memory for the ~15 MB DPD payloads.
STREAM_CHUNK_BYTES = 64 * 1024

# Responses below this stay in RAM; larger ones spill to a real temp file.
SPOOL_MAX_BYTES = 8 * 1024 * 1024


class FetchError(RuntimeError):
    """A request failed permanently (bad status, or retries exhausted)."""


def build_session() -> requests.Session:
    """A requests session with our User-Agent pre-set."""
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": config.HTTP_USER_AGENT,
            "Accept": "application/json",
        }
    )
    return session


class HttpClient:
    """Retrying, rate-limited JSON fetcher.

    Constructor arguments exist mainly so tests can inject a fake session and
    zero out the sleeps; production code just calls ``HttpClient()``.
    """

    def __init__(
        self,
        session: Optional[requests.Session] = None,
        timeout: Optional[float] = None,
        max_retries: Optional[int] = None,
        backoff_seconds: Optional[float] = None,
        courtesy_delay: Optional[float] = None,
        sleep=time.sleep,
    ) -> None:
        self.session = session if session is not None else build_session()
        self.timeout = config.HTTP_TIMEOUT_SECONDS if timeout is None else timeout
        self.max_retries = config.HTTP_MAX_RETRIES if max_retries is None else max_retries
        self.backoff_seconds = (
            config.HTTP_BACKOFF_SECONDS if backoff_seconds is None else backoff_seconds
        )
        self.courtesy_delay = (
            config.HTTP_COURTESY_DELAY if courtesy_delay is None else courtesy_delay
        )
        self._sleep = sleep
        self._last_request_at: Optional[float] = None

    # -- public -----------------------------------------------------------

    def get_json(self, url: str, params: Optional[Dict[str, Any]] = None) -> Any:
        """GET and parse a small JSON response."""
        response = self._request(url, params, stream=False)
        with response:
            try:
                return response.json()
            except ValueError as exc:
                raise FetchError("Response from {0} was not valid JSON".format(url)) from exc

    def get_json_streamed(self, url: str, params: Optional[Dict[str, Any]] = None) -> Any:
        """GET and parse a large JSON response without buffering it twice.

        ``response.json()`` keeps the raw bytes on the Response object *and*
        builds a decoded copy. The DPD bulk pulls are 10-15 MB each, so we read
        the socket straight into a spooled temp file and parse from there --
        the Response never accumulates ``.content``.
        """
        response = self._request(url, params, stream=True)
        with tempfile.SpooledTemporaryFile(max_size=SPOOL_MAX_BYTES) as buffer:
            with response:
                for chunk in response.iter_content(chunk_size=STREAM_CHUNK_BYTES):
                    if chunk:
                        buffer.write(chunk)
            buffer.seek(0)
            try:
                return json.load(buffer)
            except ValueError as exc:
                raise FetchError("Response from {0} was not valid JSON".format(url)) from exc

    # -- internals --------------------------------------------------------

    def _request(
        self, url: str, params: Optional[Dict[str, Any]], stream: bool
    ) -> requests.Response:
        attempts = self.max_retries + 1
        last_error: Optional[BaseException] = None

        for attempt in range(attempts):
            if attempt:
                self._sleep(self._backoff_for(attempt))
            self._wait_for_courtesy_delay()

            try:
                response = self.session.get(
                    url, params=params, timeout=self.timeout, stream=stream
                )
            except requests.RequestException as exc:
                last_error = exc
                log.warning(
                    "GET %s failed (attempt %d/%d): %s", url, attempt + 1, attempts, exc
                )
                continue

            status = response.status_code
            if status in RETRYABLE_STATUS:
                retry_after = _retry_after_seconds(response)
                response.close()
                last_error = FetchError("HTTP {0} from {1}".format(status, url))
                log.warning(
                    "GET %s returned %d (attempt %d/%d)", url, status, attempt + 1, attempts
                )
                if retry_after is not None and attempt + 1 < attempts:
                    self._sleep(retry_after)
                continue

            if status >= 400:
                response.close()
                raise FetchError("HTTP {0} from {1} (not retryable)".format(status, url))

            return response

        raise FetchError(
            "GET {0} failed after {1} attempt(s): {2}".format(url, attempts, last_error)
        ) from last_error

    def _backoff_for(self, attempt: int) -> float:
        # Exponential: base, base*2, base*4 ...
        return self.backoff_seconds * (2 ** (attempt - 1))

    def _wait_for_courtesy_delay(self) -> None:
        if self.courtesy_delay <= 0:
            return
        if self._last_request_at is not None:
            elapsed = time.monotonic() - self._last_request_at
            remaining = self.courtesy_delay - elapsed
            if remaining > 0:
                self._sleep(remaining)
        self._last_request_at = time.monotonic()


def _retry_after_seconds(response: requests.Response) -> Optional[float]:
    """Honour a numeric Retry-After header when the server sends one."""
    raw = response.headers.get("Retry-After")
    if not raw:
        return None
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return None  # HTTP-date form; our own backoff is good enough
