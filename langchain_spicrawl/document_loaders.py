"""Spicrawl document loader."""

from __future__ import annotations

import logging
import os
import re
from collections.abc import AsyncIterator, Iterator, Sequence
from typing import Any

from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document

from langchain_spicrawl._client import (
    DEFAULT_MAX_RETRIES,
    DEFAULT_TIMEOUT,
    ScrapeResult,
    SpicrawlClient,
    SpicrawlError,
    crawl_problem,
)

logger = logging.getLogger(__name__)

_TITLE = re.compile(r"^#[ \t]+(.+?)[ \t]*$", re.MULTILINE)


def _document(result: ScrapeResult) -> Document:
    title = _TITLE.search(result.content)
    metadata: dict[str, Any] = {
        "source": result.url,
        "title": title.group(1) if title else None,
        "final_url": result.final_url,
        "target_status": result.target_status,
        "credits_charged": result.credits_charged,
        "engine": result.engine,
        "cache_state": result.cache_state,
        "request_id": result.request_id,
    }
    return Document(
        page_content=result.content, metadata={k: v for k, v in metadata.items() if v is not None}
    )


class SpicrawlLoader(BaseLoader):
    """Load web pages as markdown `Document` objects with the Spicrawl API.

    Setup:
        Install ``langchain-spicrawl`` and set the ``SPICRAWL_API_KEY`` environment
        variable (keys start with ``spicrawl_live_`` or ``spicrawl_test_``).

        .. code-block:: bash

            pip install -U langchain-spicrawl
            export SPICRAWL_API_KEY="spicrawl_live_..."

    Instantiate:
        .. code-block:: python

            from langchain_spicrawl import SpicrawlLoader

            loader = SpicrawlLoader(
                ["https://example.com", "https://example.org"],
                scrape_options={"js_render": True, "wait_for": ".content"},
            )

    Lazy load:
        .. code-block:: python

            for doc in loader.lazy_load():
                print(doc.metadata["source"], doc.page_content[:100])

    Async load:
        .. code-block:: python

            docs = await loader.aload()

    With no engine options a page runs ``mode=auto``: a plain fetch, then JavaScript rendering,
    then a full browser, only when the step before was blocked or empty. It costs 1 credit for a
    fetch, 1 for JavaScript and 2 for a full browser; failures cost 0. ``js_render=False`` forces
    a plain fetch and ``js_render=True`` forces JavaScript rendering (1 credit), for a page that loads part of its
    content with scripts. Pages are fetched one after the other;
    for thousands of URLs use the Spicrawl batch API.

    Metadata keys: ``source`` (the URL you passed), ``title`` (first ``#`` heading),
    ``final_url``, ``target_status`` (the site's HTTP status), ``credits_charged``,
    ``engine`` (rendering tier), ``cache_state`` and ``request_id``.
    """

    def __init__(
        self,
        urls: str | Sequence[str],
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        scrape_options: dict[str, Any] | None = None,
        continue_on_failure: bool = False,
        timeout: float = DEFAULT_TIMEOUT,
        max_retries: int = DEFAULT_MAX_RETRIES,
    ) -> None:
        """Create a loader.

        Args:
            urls: One URL or a list of URLs.
            api_key: Spicrawl API key. Defaults to the ``SPICRAWL_API_KEY`` environment variable.
            base_url: API base URL. Defaults to ``SPICRAWL_BASE_URL`` or ``https://api.spicrawl.com``.
            scrape_options: Extra ``POST /v1/scrape`` fields sent with every URL, for example
                ``js_render``, ``wait_for``, ``proxy``, ``include_tags``, ``exclude_tags`` or
                ``main_content_only``. ``response_format`` is always ``markdown``.
            continue_on_failure: Log and skip a URL that fails instead of raising.
            timeout: Seconds to wait for each response.
            max_retries: Retries of errors the API marks retryable (rate limits, timeouts).
        """
        key = api_key or os.environ.get("SPICRAWL_API_KEY")
        if not key:
            msg = "No API key: pass api_key=... or set the SPICRAWL_API_KEY environment variable."
            raise ValueError(msg)
        self.urls = [urls] if isinstance(urls, str) else list(urls)
        self.scrape_options = dict(scrape_options or {})
        self.continue_on_failure = continue_on_failure
        self._client = SpicrawlClient(key, base_url, timeout=timeout, max_retries=max_retries)

    def lazy_load(self) -> Iterator[Document]:
        """Scrape each URL in order and yield one `Document` per page."""
        for url in self.urls:
            try:
                yield _document(self._client.scrape(url, self.scrape_options))
            except SpicrawlError as err:
                if not self.continue_on_failure:
                    raise
                logger.warning("Skipping %s: %s", url, err)

    async def alazy_load(self) -> AsyncIterator[Document]:
        """Async :meth:`lazy_load`."""
        for url in self.urls:
            try:
                yield _document(await self._client.ascrape(url, self.scrape_options))
            except SpicrawlError as err:
                if not self.continue_on_failure:
                    raise
                logger.warning("Skipping %s: %s", url, err)


# The description goes in page_content, so it is not repeated in metadata.
_PRIVATE = ("people", "contact_lookup_source", "description")


def _job_document(job: dict[str, Any], include_description: bool) -> Document:
    head = [job.get(k) for k in ("title", "company", "location")]
    if include_description:
        head.append(job.get("description"))
    metadata = {k: v for k, v in job.items() if k not in _PRIVATE and v is not None}
    return Document(page_content="\n".join(str(p) for p in head if p), metadata=metadata)


class SpicrawlJobsLoader(BaseLoader):
    """Load job postings from Spicrawl's job index as `Document` objects.

    Instantiate:
        .. code-block:: python

            from langchain_spicrawl import SpicrawlJobsLoader

            loader = SpicrawlJobsLoader(
                title="data engineer",
                workplace=["remote"],
                posted_within="7d",
                limit=50,
                max_pages=3,
                include_description=True,
            )
            docs = loader.load()

    Each search request costs 2 credits; ``max_pages`` bounds how many are made. Pages are read
    by following ``next_cursor`` and the loader stops early when the index has no more.

    ``page_content`` is the title, company and location, one per line, plus the description when
    ``include_description`` is set. ``metadata`` holds the posting's fields (``id``, ``platform``,
    ``company``, ``apply_url``, ``workplace``, ``skills``, ``salary``, ``posted_at``, ...).
    Contact fields are never loaded.
    """

    def __init__(
        self,
        *,
        title: str | None = None,
        region: str | None = None,
        country: str | None = None,
        workplace: list[str] | None = None,
        posted_within: str | None = None,
        skills: list[str] | None = None,
        seniority: list[str] | None = None,
        employment_type: list[str] | None = None,
        visa_sponsorship: bool | None = None,
        salary_min: float | None = None,
        salary_currency: str | None = None,
        limit: int = 25,
        max_pages: int = 1,
        include_description: bool = False,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        max_retries: int = DEFAULT_MAX_RETRIES,
    ) -> None:
        """Create a loader.

        Args:
            title: Job title keywords (words ANDed, ``"quoted phrase"``, ``-exclude``).
            region: Country name or code, or a city.
            country: ISO 3166-1 alpha-2 country code.
            workplace: ``remote``, ``hybrid`` and/or ``onsite``.
            posted_within: ``1h`` to ``72h`` or ``1d`` to ``30d``.
            skills: Skills that must all match.
            seniority: ``intern``, ``entry``, ``mid``, ``senior``, ``lead``, ``executive``.
            employment_type: ``full_time``, ``part_time``, ``contract``, ``internship``,
                ``temporary``.
            visa_sponsorship: ``True`` keeps only postings that sponsor visas.
            salary_min: Minimum yearly salary.
            salary_currency: ISO 4217 currency of ``salary_min``.
            limit: Postings per request, 1 to 50.
            max_pages: Requests to make, following ``next_cursor``. The API needs ``title`` or at
                least one filter.
            include_description: Ask the API for the posting text and add it to ``page_content``.
            api_key: Spicrawl API key. Defaults to the ``SPICRAWL_API_KEY`` environment variable.
            base_url: API base URL. Defaults to ``SPICRAWL_BASE_URL`` or ``https://api.spicrawl.com``.
            timeout: Seconds to wait for each response.
            max_retries: Retries of errors the API marks retryable (rate limits, timeouts).
        """
        key = api_key or os.environ.get("SPICRAWL_API_KEY")
        if not key:
            msg = "No API key: pass api_key=... or set the SPICRAWL_API_KEY environment variable."
            raise ValueError(msg)
        self.params: dict[str, Any] = {
            "title": title,
            "region": region,
            "country": country,
            "workplace": workplace,
            "posted_within": posted_within,
            "skills": skills,
            "seniority": seniority,
            "employment_type": employment_type,
            "visa_sponsorship": visa_sponsorship,
            "salary_min": salary_min,
            "salary_currency": salary_currency,
            "limit": limit,
            "include_description": include_description,
        }
        self.max_pages = max(1, max_pages)
        self.include_description = include_description
        self._client = SpicrawlClient(key, base_url, timeout=timeout, max_retries=max_retries)

    def lazy_load(self) -> Iterator[Document]:
        """Yield one `Document` per posting, following ``next_cursor`` up to ``max_pages``."""
        cursor = None
        for _ in range(self.max_pages):
            body = self._client.jobs_search({**self.params, "cursor": cursor})
            for job in body.get("jobs") or []:
                yield _job_document(job, self.include_description)
            cursor = body.get("next_cursor")
            if not cursor:
                return

    async def alazy_load(self) -> AsyncIterator[Document]:
        """Async :meth:`lazy_load`."""
        cursor = None
        for _ in range(self.max_pages):
            body = await self._client.ajobs_search({**self.params, "cursor": cursor})
            for job in body.get("jobs") or []:
                yield _job_document(job, self.include_description)
            cursor = body.get("next_cursor")
            if not cursor:
                return


def _crawl_document(page: dict[str, Any], crawl_id: str) -> Document:
    metadata: dict[str, Any] = {
        **(page.get("metadata") or {}),  # title, description, lang, canonical, content_truncated
        "source": page.get("url"),
        "crawl_id": crawl_id,
        "depth": page.get("depth"),
        "target_status": page.get("target_status"),
        "credits_charged": page.get("credits"),
        "links": page.get("links"),
    }
    return Document(
        page_content=page.get("content") or "",
        metadata={k: v for k, v in metadata.items() if v is not None},
    )


class SpicrawlCrawlLoader(BaseLoader):
    """Crawl a site with the Spicrawl API and load one `Document` per page.

    Instantiate:
        .. code-block:: python

            from langchain_spicrawl import SpicrawlCrawlLoader

            loader = SpicrawlCrawlLoader(
                "https://docs.example.com", limit=50, include_paths=["/docs/*"]
            )
            docs = loader.load()

    The crawl runs on Spicrawl's side. The loader starts it, polls until it ends, then reads the
    ``done`` pages. Each load starts a new crawl and is billed: 1 credit per page (3 with
    ``js_render``), plus 1 for ``robots.txt`` and for each sitemap file. A crawl still running
    after ``wait_timeout`` is cancelled. An organization can run 2 crawls at once.

    Metadata keys: ``source`` (the page URL), ``crawl_id``, ``depth``, ``target_status``,
    ``credits_charged``, ``title``, ``description``, ``lang``, ``canonical``,
    ``content_truncated`` and ``links``; a key with no value is left out.
    """

    def __init__(
        self,
        url: str,
        *,
        limit: int = 10,
        max_depth: int | None = None,
        include_paths: list[str] | None = None,
        exclude_paths: list[str] | None = None,
        allow_subdomains: bool | None = None,
        sitemap: str | None = None,
        ignore_query_params: bool | None = None,
        max_credits: int | None = None,
        scrape_options: dict[str, Any] | None = None,
        continue_on_failure: bool = False,
        wait_timeout: float = 600.0,
        poll_interval: float = 2.0,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        max_retries: int = DEFAULT_MAX_RETRIES,
    ) -> None:
        """Create a loader.

        Args:
            url: Where the crawl starts.
            limit: Most pages to crawl. The ceiling depends on your plan.
            max_depth: Link hops from ``url``, 0 to 10 (API default 3).
            include_paths: Crawl only paths that match; ``*`` matches any characters.
            exclude_paths: Skip paths that match.
            allow_subdomains: Also crawl subdomains of the start host.
            sitemap: ``include`` (API default), ``skip`` or ``only``.
            ignore_query_params: Treat URLs that differ only in the query string as one page.
            max_credits: Hard cap on the credits the crawl may spend.
            scrape_options: How each page is fetched: ``response_format`` (``markdown``,
                ``html``, ``text``), ``main_content_only``, ``js_render``, ``wait_for``,
                ``timeout``, ``mode`` and ``links``.
            continue_on_failure: When the crawl fails, is cancelled or times out, log it and load
                the pages it finished instead of raising.
            wait_timeout: Seconds to wait for the crawl before cancelling it.
            poll_interval: Seconds between status checks.
            api_key: Spicrawl API key. Defaults to the ``SPICRAWL_API_KEY`` environment variable.
            base_url: API base URL. Defaults to ``SPICRAWL_BASE_URL`` or ``https://api.spicrawl.com``.
            timeout: Seconds to wait for each response.
            max_retries: Retries of errors the API marks retryable, and of failed reads.
        """
        key = api_key or os.environ.get("SPICRAWL_API_KEY")
        if not key:
            msg = "No API key: pass api_key=... or set the SPICRAWL_API_KEY environment variable."
            raise ValueError(msg)
        self.url = url
        self.limit = limit
        self.params: dict[str, Any] = {
            "max_depth": max_depth,
            "include_paths": include_paths,
            "exclude_paths": exclude_paths,
            "allow_subdomains": allow_subdomains,
            "sitemap": sitemap,
            "ignore_query_params": ignore_query_params,
            "max_credits": max_credits,
            "scrape_options": scrape_options,
        }
        self.continue_on_failure = continue_on_failure
        self.wait_timeout = wait_timeout
        self.poll_interval = poll_interval
        self._client = SpicrawlClient(key, base_url, timeout=timeout, max_retries=max_retries)

    def _check(self, crawl: dict[str, Any]) -> None:
        err = crawl_problem(crawl)
        if err is None:
            return
        if not self.continue_on_failure:
            raise err
        logger.warning("Loading the finished pages only. %s", err)

    def lazy_load(self) -> Iterator[Document]:
        """Run the crawl, then yield one `Document` per finished page."""
        crawl_id = self._client.crawl_start(self.url, self.limit, **self.params)["id"]
        self._check(self._client.crawl_wait(crawl_id, self.wait_timeout, self.poll_interval))
        for page in self._client.iter_done_pages(crawl_id):
            yield _crawl_document(page, crawl_id)

    async def alazy_load(self) -> AsyncIterator[Document]:
        """Async :meth:`lazy_load`."""
        started = await self._client.acrawl_start(self.url, self.limit, **self.params)
        crawl_id = started["id"]
        self._check(await self._client.acrawl_wait(crawl_id, self.wait_timeout, self.poll_interval))
        async for page in self._client.aiter_done_pages(crawl_id):
            yield _crawl_document(page, crawl_id)
