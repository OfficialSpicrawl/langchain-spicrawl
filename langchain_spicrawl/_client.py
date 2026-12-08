"""Minimal client for ``/v1/scrape``, ``/v1/jobs/search``, ``/v1/brand``, ``/v1/map`` and
``/v1/crawl``.

Internal: use the loaders or the tools.
"""

from __future__ import annotations

import asyncio
import os
import random
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import suppress
from dataclasses import dataclass
from importlib import metadata
from typing import Any
from urllib.parse import quote

import httpx

try:
    VERSION = metadata.version("langchain-spicrawl")
except metadata.PackageNotFoundError:  # pragma: no cover - not installed
    VERSION = "0.0.0"

DEFAULT_BASE_URL = "https://api.spicrawl.com"
DEFAULT_TIMEOUT = 120.0
DEFAULT_MAX_RETRIES = 2
MAX_RETRY_WAIT = 30.0
"""Never sleep longer than this for a ``Retry-After``; a longer wait is raised instead."""


class SpicrawlError(Exception):
    """A failed API call.

    ``code`` is the API's stable error code (``ERR::FAMILY::NAME``) or one of
    ``TARGET_STATUS`` (the site answered 4xx/5xx), ``CONNECTION`` (no response),
    ``CRAWL_FAILED``, ``CRAWL_CANCELLED`` and ``CRAWL_TIMED_OUT``.
    """

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        status: int | None = None,
        retryable: bool = False,
        retry_after: float | None = None,
        request_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status = status
        self.retryable = retryable
        self.retry_after = retry_after
        self.request_id = request_id


@dataclass(frozen=True)
class ScrapeResult:
    """One successfully scraped page."""

    url: str
    content: str
    final_url: str | None = None
    target_status: int | None = None
    credits_charged: int | None = None
    engine: str | None = None
    cache_state: str | None = None
    request_id: str | None = None


def _int(value: str | None) -> int | None:
    try:
        return int(float(value)) if value else None
    except ValueError:
        return None


def _problem(resp: httpx.Response) -> SpicrawlError:
    """Turn an ``application/problem+json`` (or any non-2xx) response into an error."""
    request_id = resp.headers.get("x-request-id")
    try:
        body = resp.json()
    except ValueError:
        body = None
    if not isinstance(body, dict) or "code" not in body:
        return SpicrawlError(
            f"Spicrawl API returned HTTP {resp.status_code}.",
            status=resp.status_code,
            request_id=request_id,
        )
    message = f"{body['code']}: {body.get('detail') or body.get('title') or 'request failed'}"
    hint = (body.get("diagnostics") or {}).get("hint")
    if hint:
        message += f" Hint: {hint}"
    retry_after = body.get("retry_after_seconds")
    if retry_after is None:
        try:
            retry_after = float(resp.headers["retry-after"])
        except (KeyError, ValueError):
            retry_after = None
    return SpicrawlError(
        message,
        code=body["code"],
        status=resp.status_code,
        retryable=body.get("retryable") is True,
        retry_after=retry_after,
        request_id=body.get("request_id") or request_id,
    )


def _compact(params: dict[str, Any]) -> dict[str, Any]:
    """Drop unset fields: the API treats ``None``, ``""`` and ``[]`` as omitted."""
    return {k: v for k, v in params.items() if v is not None and v != "" and v != []}


def _parse(url: str, resp: httpx.Response) -> ScrapeResult:
    if not resp.is_success:
        raise _problem(resp)
    h = resp.headers
    target_status = _int(h.get("x-target-status"))
    if h.get("content-type", "").split(";")[0].strip().lower().endswith("json"):
        # extract / links / autoparse / ... force the JSON envelope; the page is `content`.
        body = resp.json()
        text = body.get("content") or ""
        target_status = target_status or body.get("status")
    else:
        text = resp.text
    request_id = h.get("x-request-id")
    if target_status is not None and target_status >= 400:
        # HTTP 200 + X-Target-Status 403/500 is a block or error page, billed 0: not content.
        raise SpicrawlError(
            f"{url} answered HTTP {target_status}; no usable content was returned.",
            code="TARGET_STATUS",
            status=resp.status_code,
            request_id=request_id,
        )
    return ScrapeResult(
        url=url,
        content=text,
        final_url=h.get("x-final-url"),
        target_status=target_status,
        credits_charged=_int(h.get("x-credits-charged")),
        engine=h.get("x-engine"),
        cache_state=h.get("cache-state"),
        request_id=request_id,
    )


def _checked(resp: httpx.Response) -> httpx.Response:
    """Raise for a failed call.

    A completed scrape carries ``X-Engine``; with ``original_status`` it keeps the site's own 4xx or
    5xx status and is still a success unless the body is a problem document.
    """
    relayed = "x-engine" in resp.headers and "problem+json" not in resp.headers.get(
        "content-type", ""
    )
    if resp.is_success or relayed:
        return resp
    raise _problem(resp)


def _json(resp: httpx.Response) -> dict[str, Any]:
    """The JSON body of a successful response from one of the JSON routes."""
    try:
        body = resp.json()
    except ValueError as exc:
        msg = "Spicrawl API returned a body that is not JSON."
        raise SpicrawlError(
            msg, status=resp.status_code, request_id=resp.headers.get("x-request-id")
        ) from exc
    return body if isinstance(body, dict) else {}


def _wait(err: SpicrawlError, attempt: int, max_retries: int) -> float | None:
    """Seconds to wait before retrying, or ``None`` to raise.

    Only errors the server marks ``retryable`` are retried. They are refusals, billed 0, so a
    retry cannot bill twice. A dropped connection is never retried: the scrape may have run.
    """
    if attempt >= max_retries or not err.retryable:
        return None
    if err.retry_after is None:
        return float(min(0.5 * 2**attempt, 8.0) * (0.5 + random.random() / 2))
    return err.retry_after if err.retry_after <= MAX_RETRY_WAIT else None


def _allow_get_retry(method: str, err: SpicrawlError) -> None:
    """A read bills nothing, so a dropped connection or a bare gateway error can be asked again."""
    if method == "GET" and err.code in (None, "CONNECTION") and (err.status or 500) >= 500:
        err.retryable = True


def _crawl_path(crawl_id: str) -> str:
    return f"/v1/crawl/{quote(crawl_id, safe='')}"


def crawl_problem(crawl: dict[str, Any]) -> SpicrawlError | None:
    """The error for a crawl that did not complete, or ``None``."""
    status = crawl.get("status")
    if status == "completed":
        return None
    reason = f": {crawl['error']}" if crawl.get("error") else ""
    return SpicrawlError(
        f"Crawl {crawl.get('id')} {str(status).replace('_', ' ')}{reason}",
        code=f"CRAWL_{str(status).upper()}",
    )


class SpicrawlClient:
    """Sync and async Spicrawl API calls with retries."""

    # ponytail: one HTTP connection per call; share a client if a loader scrapes thousands of URLs
    # (for that, use the batch API instead).

    def __init__(
        self,
        api_key: str,
        base_url: str | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        max_retries: int = DEFAULT_MAX_RETRIES,
    ) -> None:
        self._api_key = api_key
        self.base_url = (
            base_url or os.environ.get("SPICRAWL_BASE_URL") or DEFAULT_BASE_URL
        ).rstrip("/")
        self.timeout = timeout
        self.max_retries = max(0, max_retries)

    def __repr__(self) -> str:
        return f"SpicrawlClient(base_url={self.base_url!r})"

    def _request(self, url: str, options: dict[str, Any] | None) -> dict[str, Any]:
        return {
            "headers": {
                "Authorization": f"Bearer {self._api_key}",
                "Accept": "text/markdown, application/json",
                "User-Agent": f"langchain-spicrawl/{VERSION}",
            },
            # the loader and tool promise markdown, so it overrides any `response_format` option
            "json": {**(options or {}), "url": url, "response_format": "markdown"},
        }

    def scrape(self, url: str, options: dict[str, Any] | None = None) -> ScrapeResult:
        """Scrape ``url`` and return it as markdown. Raises :class:`SpicrawlError`."""
        attempt = 0
        with httpx.Client(base_url=self.base_url, timeout=self.timeout) as http:
            while True:
                try:
                    return _parse(url, http.post("/v1/scrape", **self._request(url, options)))
                except httpx.HTTPError as exc:
                    raise SpicrawlError(
                        f"Could not reach Spicrawl: {exc}", code="CONNECTION"
                    ) from exc
                except SpicrawlError as err:
                    wait = _wait(err, attempt, self.max_retries)
                    if wait is None:
                        raise
                    time.sleep(wait)
                    attempt += 1

    async def ascrape(self, url: str, options: dict[str, Any] | None = None) -> ScrapeResult:
        """Async :meth:`scrape`."""
        attempt = 0
        async with httpx.AsyncClient(base_url=self.base_url, timeout=self.timeout) as http:
            while True:
                try:
                    return _parse(url, await http.post("/v1/scrape", **self._request(url, options)))
                except httpx.HTTPError as exc:
                    raise SpicrawlError(
                        f"Could not reach Spicrawl: {exc}", code="CONNECTION"
                    ) from exc
                except SpicrawlError as err:
                    wait = _wait(err, attempt, self.max_retries)
                    if wait is None:
                        raise
                    await asyncio.sleep(wait)
                    attempt += 1

    def _json_request(
        self, body: dict[str, Any] | None, params: dict[str, Any] | None
    ) -> dict[str, Any]:
        request: dict[str, Any] = {
            "headers": {
                "Authorization": f"Bearer {self._api_key}",
                "Accept": "application/json",
                "User-Agent": f"langchain-spicrawl/{VERSION}",
            },
        }
        if body is not None:
            request["json"] = body
        if params:
            request["params"] = params
        return request

    def send(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> httpx.Response:
        """One API call with retries. Returns the successful response; raises otherwise."""
        attempt = 0
        request = self._json_request(body, params)
        with httpx.Client(base_url=self.base_url, timeout=self.timeout) as http:
            while True:
                try:
                    try:
                        return _checked(http.request(method, path, **request))
                    except httpx.HTTPError as exc:
                        raise SpicrawlError(
                            f"Could not reach Spicrawl: {exc}", code="CONNECTION"
                        ) from exc
                except SpicrawlError as err:
                    _allow_get_retry(method, err)
                    wait = _wait(err, attempt, self.max_retries)
                    if wait is None:
                        raise
                    time.sleep(wait)
                    attempt += 1

    async def asend(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> httpx.Response:
        """Async :meth:`send`."""
        attempt = 0
        request = self._json_request(body, params)
        async with httpx.AsyncClient(base_url=self.base_url, timeout=self.timeout) as http:
            while True:
                try:
                    try:
                        return _checked(await http.request(method, path, **request))
                    except httpx.HTTPError as exc:
                        raise SpicrawlError(
                            f"Could not reach Spicrawl: {exc}", code="CONNECTION"
                        ) from exc
                except SpicrawlError as err:
                    _allow_get_retry(method, err)
                    wait = _wait(err, attempt, self.max_retries)
                    if wait is None:
                        raise
                    await asyncio.sleep(wait)
                    attempt += 1

    def _call(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return _json(self.send(method, path, body, params))

    async def _acall(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return _json(await self.asend(method, path, body, params))

    def jobs_search(self, params: dict[str, Any]) -> dict[str, Any]:
        """``POST /v1/jobs/search``: one page of postings.

        The answer holds ``jobs``, ``next_cursor`` and ``credits_used``.

        Fields that are ``None``, ``""`` or empty are dropped. Raises :class:`SpicrawlError`.
        """
        return self._call("POST", "/v1/jobs/search", _compact(params))

    async def ajobs_search(self, params: dict[str, Any]) -> dict[str, Any]:
        """Async :meth:`jobs_search`."""
        return await self._acall("POST", "/v1/jobs/search", _compact(params))

    def brand(self, url: str, include: list[str] | None = None) -> dict[str, Any]:
        """``POST /v1/brand``: a site's brand assets. ``include`` limits the sections."""
        return self._call("POST", "/v1/brand", _compact({"url": url, "include": include}))

    async def abrand(self, url: str, include: list[str] | None = None) -> dict[str, Any]:
        """Async :meth:`brand`."""
        return await self._acall("POST", "/v1/brand", _compact({"url": url, "include": include}))

    def map(self, url: str, **params: Any) -> dict[str, Any]:
        """``POST /v1/map``: a site's URLs.

        The answer holds ``links`` (each with ``url``), ``total``, ``truncated``, ``complete`` and
        ``credits_charged``. ``params`` are the other request fields; unset ones are dropped.
        """
        return self._call("POST", "/v1/map", _compact({"url": url, **params}))

    async def amap(self, url: str, **params: Any) -> dict[str, Any]:
        """Async :meth:`map`."""
        return await self._acall("POST", "/v1/map", _compact({"url": url, **params}))

    def crawl_start(self, url: str, limit: int, **params: Any) -> dict[str, Any]:
        """``POST /v1/crawl``: start a crawl. The answer holds ``id`` and ``estimate_credits``."""
        return self._call("POST", "/v1/crawl", _compact({"url": url, "limit": limit, **params}))

    async def acrawl_start(self, url: str, limit: int, **params: Any) -> dict[str, Any]:
        """Async :meth:`crawl_start`."""
        body = _compact({"url": url, "limit": limit, **params})
        return await self._acall("POST", "/v1/crawl", body)

    def crawl_status(self, crawl_id: str) -> dict[str, Any]:
        """``GET /v1/crawl/{id}``: ``status``, ``counts``, ``credits_used`` and ``error``."""
        return self._call("GET", _crawl_path(crawl_id))

    async def acrawl_status(self, crawl_id: str) -> dict[str, Any]:
        """Async :meth:`crawl_status`."""
        return await self._acall("GET", _crawl_path(crawl_id))

    def crawl_pages(
        self,
        crawl_id: str,
        *,
        status: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> dict[str, Any]:
        """``GET /v1/crawl/{id}/pages``: one batch of pages, as ``data`` and ``next_cursor``."""
        query = _compact({"status": status, "limit": limit, "cursor": cursor})
        return self._call("GET", _crawl_path(crawl_id) + "/pages", params=query)

    async def acrawl_pages(
        self,
        crawl_id: str,
        *,
        status: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> dict[str, Any]:
        """Async :meth:`crawl_pages`."""
        query = _compact({"status": status, "limit": limit, "cursor": cursor})
        return await self._acall("GET", _crawl_path(crawl_id) + "/pages", params=query)

    def crawl_cancel(self, crawl_id: str) -> dict[str, Any]:
        """``POST /v1/crawl/{id}/cancel``. A crawl that already ended is a 409."""
        return self._call("POST", _crawl_path(crawl_id) + "/cancel")

    async def acrawl_cancel(self, crawl_id: str) -> dict[str, Any]:
        """Async :meth:`crawl_cancel`."""
        return await self._acall("POST", _crawl_path(crawl_id) + "/cancel")

    def crawl_wait(
        self, crawl_id: str, wait_timeout: float, poll_interval: float
    ) -> dict[str, Any]:
        """Poll until the crawl ends and return its status.

        A crawl still running after ``wait_timeout`` seconds is cancelled (so it stops spending),
        and returned with the status ``timed_out``. If polling itself fails, the crawl is
        cancelled too (best effort) and the error is raised.
        """
        deadline = time.monotonic() + wait_timeout
        try:
            while True:
                crawl = self.crawl_status(crawl_id)
                if crawl.get("status") != "running":
                    return crawl
                if time.monotonic() >= deadline:
                    break
                time.sleep(poll_interval)
        except BaseException:
            with suppress(SpicrawlError):
                self.crawl_cancel(crawl_id)
            raise
        try:
            self.crawl_cancel(crawl_id)
        except SpicrawlError as err:
            if err.status != 409:
                raise
            return self.crawl_status(crawl_id)  # it ended between the last poll and the cancel
        return {**crawl, "status": "timed_out"}

    async def acrawl_wait(
        self, crawl_id: str, wait_timeout: float, poll_interval: float
    ) -> dict[str, Any]:
        """Async :meth:`crawl_wait`."""
        deadline = time.monotonic() + wait_timeout
        try:
            while True:
                crawl = await self.acrawl_status(crawl_id)
                if crawl.get("status") != "running":
                    return crawl
                if time.monotonic() >= deadline:
                    break
                await asyncio.sleep(poll_interval)
        except BaseException:
            with suppress(SpicrawlError):
                await self.acrawl_cancel(crawl_id)
            raise
        try:
            await self.acrawl_cancel(crawl_id)
        except SpicrawlError as err:
            if err.status != 409:
                raise
            return await self.acrawl_status(crawl_id)
        return {**crawl, "status": "timed_out"}

    def iter_done_pages(self, crawl_id: str) -> Iterator[dict[str, Any]]:
        """Every ``done`` page of a crawl, following ``next_cursor``."""
        cursor = None
        while True:
            body = self.crawl_pages(crawl_id, status="done", limit=50, cursor=cursor)
            yield from body.get("data") or []
            cursor = body.get("next_cursor")
            if not cursor:
                return

    async def aiter_done_pages(self, crawl_id: str) -> AsyncIterator[dict[str, Any]]:
        """Async :meth:`iter_done_pages`."""
        cursor = None
        while True:
            body = await self.acrawl_pages(crawl_id, status="done", limit=50, cursor=cursor)
            for page in body.get("data") or []:
                yield page
            cursor = body.get("next_cursor")
            if not cursor:
                return
