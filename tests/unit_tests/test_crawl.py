import json
from typing import Any

import httpx
import pytest
import respx
from langchain_tests.unit_tests import ToolsUnitTests
from pydantic import ValidationError

from langchain_spicrawl import (
    SpicrawlCrawlLoader,
    SpicrawlCrawlTool,
    SpicrawlError,
    SpicrawlMapTool,
)

MAP = "https://api.spicrawl.com/v1/map"
CRAWL = "https://api.spicrawl.com/v1/crawl"
ONE = f"{CRAWL}/c1"
PAGES = f"{ONE}/pages"
CANCEL = f"{ONE}/cancel"
SITE = "https://example.com"


def ok(body: dict[str, Any], status: int = 200) -> httpx.Response:
    return httpx.Response(status, json=body)


def problem(code: str, status: int) -> httpx.Response:
    body = {"code": code, "status": status, "retryable": False, "detail": "It broke."}
    return httpx.Response(status, json=body, headers={"content-type": "application/problem+json"})


def crawl(status: str, error: str | None = None) -> httpx.Response:
    return ok({"id": "c1", "status": status, "error": error})


def pages(*names: str, cursor: str | None = None) -> httpx.Response:
    data = [
        {
            "url": f"{SITE}/{n}",
            "depth": 1,
            "status": "done",
            "reason": None,
            "target_status": 200,
            "credits": 1,
            "content": f"# {n}",
            "metadata": {"title": n},
        }
        for n in names
    ]
    return ok({"data": data, "next_cursor": cursor})


def start() -> respx.Route:
    return respx.post(CRAWL).mock(return_value=ok({"id": "c1", "status": "running"}, 202))


class TestSpicrawlMapToolUnit(ToolsUnitTests):
    @property
    def tool_constructor(self) -> type[SpicrawlMapTool]:
        return SpicrawlMapTool

    @property
    def tool_constructor_params(self) -> dict[str, Any]:
        return {"api_key": "spicrawl_test_unit"}

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"url": SITE}


class TestSpicrawlCrawlToolUnit(ToolsUnitTests):
    @property
    def tool_constructor(self) -> type[SpicrawlCrawlTool]:
        return SpicrawlCrawlTool

    @property
    def tool_constructor_params(self) -> dict[str, Any]:
        return {"api_key": "spicrawl_test_unit"}

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"url": SITE, "limit": 5}


MAPPED = {
    "url": f"{SITE}/",
    "links": [{"url": f"{SITE}/"}, {"url": f"{SITE}/a", "source": "sitemap"}],
    "total": 7,
    "truncated": True,
    "complete": True,
    "credits_charged": 3,
}


@respx.mock
async def test_map_tool_output_and_body() -> None:
    route = respx.post(MAP).mock(return_value=ok(MAPPED))
    expected = f"{SITE}/\n{SITE}/a\n2 of 7 URLs shown\ncredits used: 3"
    assert SpicrawlMapTool().invoke({"url": SITE}) == expected
    assert await SpicrawlMapTool().ainvoke({"url": SITE}) == expected
    assert json.loads(route.calls.last.request.content) == {"url": SITE, "limit": 100}


@respx.mock
def test_map_tool_output_is_bounded() -> None:
    respx.post(MAP).mock(return_value=ok(MAPPED))
    assert "1 of 7 URLs shown" in SpicrawlMapTool(max_chars=25).invoke({"url": SITE})


@respx.mock
def test_map_tool_error_is_text() -> None:
    respx.post(MAP).mock(return_value=problem("ERR::LIMIT::QUOTA_EXCEEDED", 402))
    assert SpicrawlMapTool().invoke({"url": SITE}).startswith("ERR::LIMIT::QUOTA_EXCEEDED")


@pytest.mark.parametrize(
    ("tool", "limit"), [(SpicrawlMapTool, 1001), (SpicrawlCrawlTool, 51), (SpicrawlCrawlTool, 0)]
)
def test_tool_limits_are_bounded(
    tool: type[SpicrawlMapTool] | type[SpicrawlCrawlTool], limit: int
) -> None:
    with pytest.raises(ValidationError):
        tool().invoke({"url": SITE, "limit": limit})


@respx.mock
def test_loader_polls_then_follows_the_cursor() -> None:
    started = start()
    respx.get(ONE).mock(side_effect=[crawl("running"), crawl("completed")])
    listed = respx.get(PAGES).mock(side_effect=[pages("a", cursor="n2"), pages("b")])
    docs = SpicrawlCrawlLoader(SITE, include_paths=["/docs/*"], max_depth=0).load()

    assert [d.page_content for d in docs] == ["# a", "# b"]
    assert docs[0].metadata == {
        "title": "a",
        "source": f"{SITE}/a",
        "crawl_id": "c1",
        "depth": 1,
        "target_status": 200,
        "credits_charged": 1,
    }
    assert json.loads(started.calls.last.request.content) == {
        "url": SITE,
        "limit": 10,
        "max_depth": 0,
        "include_paths": ["/docs/*"],
    }
    assert dict(listed.calls[0].request.url.params) == {"status": "done", "limit": "50"}
    assert listed.calls[1].request.url.params["cursor"] == "n2"


@respx.mock
async def test_loader_async() -> None:
    start()
    respx.get(ONE).mock(side_effect=[crawl("running"), crawl("completed")])
    respx.get(PAGES).mock(side_effect=[pages("a", cursor="n2"), pages("b")])
    docs = await SpicrawlCrawlLoader(SITE).aload()
    assert [d.page_content for d in docs] == ["# a", "# b"]


@pytest.mark.parametrize("status", ["failed", "cancelled"])
@respx.mock(assert_all_called=False)
def test_loader_crawl_that_did_not_complete(status: str) -> None:
    start()
    respx.get(ONE).mock(return_value=crawl(status, "robots.txt unreachable"))
    respx.get(PAGES).mock(return_value=pages("a"))
    with pytest.raises(SpicrawlError, match="robots.txt unreachable") as info:
        SpicrawlCrawlLoader(SITE).load()
    assert info.value.code == f"CRAWL_{status.upper()}"
    assert len(SpicrawlCrawlLoader(SITE, continue_on_failure=True).load()) == 1


@respx.mock(assert_all_called=False)
async def test_loader_timeout_cancels_the_crawl() -> None:
    start()
    respx.get(ONE).mock(return_value=crawl("running"))
    cancel = respx.post(CANCEL).mock(return_value=crawl("cancelled"))
    with pytest.raises(SpicrawlError) as info:
        SpicrawlCrawlLoader(SITE, wait_timeout=0).load()
    assert info.value.code == "CRAWL_TIMED_OUT"
    with pytest.raises(SpicrawlError):
        await SpicrawlCrawlLoader(SITE, wait_timeout=0).aload()
    assert cancel.call_count == 2


@respx.mock
def test_loader_crawl_that_ends_before_the_cancel() -> None:
    start()
    respx.get(ONE).mock(side_effect=[crawl("running"), crawl("completed")])
    respx.post(CANCEL).mock(return_value=problem("ERR::REQUEST::CONFLICT", 409))
    respx.get(PAGES).mock(return_value=pages("a"))
    assert len(SpicrawlCrawlLoader(SITE, wait_timeout=0).load()) == 1


@respx.mock
def test_loader_retries_a_dropped_poll() -> None:
    start()
    respx.get(ONE).mock(
        side_effect=[httpx.ReadTimeout("slow"), httpx.Response(502), crawl("completed")]
    )
    respx.get(PAGES).mock(return_value=pages("a"))
    assert len(SpicrawlCrawlLoader(SITE).load()) == 1


@respx.mock
def test_loader_cancels_when_polling_fails() -> None:
    start()
    respx.get(ONE).mock(return_value=problem("ERR::AUTH::INVALID_KEY", 401))
    cancel = respx.post(CANCEL).mock(return_value=crawl("cancelled"))
    with pytest.raises(SpicrawlError, match="INVALID_KEY"):
        SpicrawlCrawlLoader(SITE).load()
    assert cancel.called


@respx.mock
async def test_crawl_tool_output_and_body() -> None:
    started = start()
    respx.get(ONE).mock(return_value=crawl("completed"))
    respx.get(PAGES).mock(return_value=pages("a", "b"))
    expected = f"=== {SITE}/a\n# a\n\n=== {SITE}/b\n# b\n\npages: 2"
    assert SpicrawlCrawlTool().invoke({"url": SITE}) == expected
    assert await SpicrawlCrawlTool().ainvoke({"url": SITE}) == expected
    assert json.loads(started.calls.last.request.content) == {
        "url": SITE,
        "limit": 10,
        "max_credits": 100,
    }
    assert "[truncated]" in SpicrawlCrawlTool(max_chars=4).invoke({"url": SITE})


@respx.mock
def test_crawl_tool_partial_and_failed() -> None:
    start()
    respx.get(ONE).mock(return_value=crawl("failed", "every page failed"))
    respx.get(PAGES).mock(side_effect=[pages("a"), pages()])
    assert "Partial result. Crawl c1 failed" in SpicrawlCrawlTool().invoke({"url": SITE})
    assert SpicrawlCrawlTool().invoke({"url": SITE}) == "Crawl c1 failed: every page failed"
