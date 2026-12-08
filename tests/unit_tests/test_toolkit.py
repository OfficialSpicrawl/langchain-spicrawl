import json
from typing import Any

import httpx
import pytest
import respx
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import ValidationError

from langchain_spicrawl import SpicrawlToolkit

API = "https://api.spicrawl.com/v1"
BROWSER = "bs" + "0" * 24

DESTRUCTIVE = {
    "spicrawl_batch_cancel",
    "spicrawl_crawl_cancel",
    "spicrawl_monitor_delete",
    "spicrawl_session_delete",
    "spicrawl_session_release",
    "spicrawl_webhook_delete",
}
SECRET = {"spicrawl_session_context", "spicrawl_webhook_create"}
BOTH = "spicrawl_webhook_rotate_secret"


def tool(name: str) -> BaseTool:
    kit = SpicrawlToolkit(include_destructive=True, include_secrets=True)
    return next(t for t in kit.get_tools() if t.name == name)


def names(**flags: bool) -> set[str]:
    return {t.name for t in SpicrawlToolkit(**flags).get_tools()}


def test_default_set_leaves_out_destructive_and_secret_tools() -> None:
    everything = names(include_destructive=True, include_secrets=True)
    assert len(everything) == len(
        SpicrawlToolkit(include_destructive=True, include_secrets=True).get_tools()
    )
    assert everything - names() == DESTRUCTIVE | SECRET | {BOTH}
    assert names(include_destructive=True) - names() == DESTRUCTIVE
    assert names(include_secrets=True) - names() == SECRET
    assert not any(n.startswith(("spicrawl_docs", "spicrawl_feedback")) for n in everything)


def test_every_schema_builds_for_a_model() -> None:
    for item in SpicrawlToolkit(include_destructive=True, include_secrets=True).get_tools():
        assert item.description
        schema: Any = item.tool_call_schema
        schema.model_json_schema()
    assert "from" in tool("spicrawl_usage").args
    function = convert_to_openai_tool(tool("spicrawl_usage"))["function"]
    assert function["name"] == "spicrawl_usage"
    assert "Billing-grade" in function["description"]
    assert "from" in function["parameters"]["properties"]


def test_unknown_argument_is_refused() -> None:
    with pytest.raises(ValidationError):
        tool("spicrawl_batch_status").invoke({"job_id": "j1", "nope": 1})


# (tool, arguments, method, path, query, body)
ROUTES: list[tuple[str, dict[str, Any], str, str, dict[str, str], Any]] = [
    ("spicrawl_crawl_status", {"crawl_id": "c1"}, "GET", "/crawl/c1", {}, None),
    ("spicrawl_crawls_list", {}, "GET", "/crawl", {}, None),
    ("spicrawl_crawl_cancel", {"crawl_id": "c1"}, "POST", "/crawl/c1/cancel", {}, None),
    (
        "spicrawl_crawl_start",
        {"url": "https://a.test", "limit": 5, "render": True},
        "POST",
        "/crawl",
        {},
        {"url": "https://a.test", "limit": 5, "scrape_options": {"js_render": True}},
    ),
    (
        "spicrawl_batch_submit",
        {"urls": ["https://a.test"], "render": True},
        "POST",
        "/batch",
        {},
        {"urls": ["https://a.test"], "js_render": True, "response_format": "markdown"},
    ),
    ("spicrawl_batch_list", {"limit": 5}, "GET", "/batch", {"limit": "5"}, None),
    (
        "spicrawl_batch_task_content",
        {"job_id": "j1", "seq": 0},
        "GET",
        "/batch/j1/tasks/0/content",
        {},
        None,
    ),
    ("spicrawl_batch_retry", {"job_id": "j1"}, "POST", "/batch/j1/retry", {}, None),
    ("spicrawl_session_create", {"engine": "js"}, "POST", "/sessions", {}, {"engine": "js"}),
    (
        "spicrawl_session_release",
        {"session_id": "s1", "force": True},
        "POST",
        "/sessions/s1/release",
        {"force": "true"},
        None,
    ),
    ("spicrawl_session_delete", {"session_id": "s1"}, "DELETE", "/sessions/s1", {}, None),
    (
        "spicrawl_browser_live_view",
        {"session_id": BROWSER},
        "POST",
        f"/browser/sessions/{BROWSER}/live",
        {},
        None,
    ),
    (
        "spicrawl_browser_control",
        {"session_id": BROWSER, "action": "release"},
        "POST",
        f"/browser/sessions/{BROWSER}/release",
        {},
        None,
    ),
    (
        "spicrawl_usage",
        {"from": "2026-12-01", "metrics": ["requests", "credits"]},
        "GET",
        "/usage",
        {"from": "2026-12-01", "metrics": "requests,credits"},
        None,
    ),
    ("spicrawl_request_get", {"id": "r/1"}, "GET", "/requests/r%2F1", {}, None),
    ("spicrawl_webhook_test", {"webhook_id": "w1"}, "POST", "/webhooks/w1/test", {}, None),
    (
        "spicrawl_monitor_update",
        {"monitor_id": "m1", "selector": None},
        "PATCH",
        "/monitors/m1",
        {},
        {"selector": None},
    ),
    (
        "spicrawl_monitors_latest_changes",
        {"unreviewed_only": True},
        "GET",
        "/monitors/latest-changes",
        {"reviewed": "false"},
        None,
    ),
]


@pytest.mark.parametrize(("name", "args", "method", "path", "query", "body"), ROUTES)
@respx.mock
def test_route(
    name: str,
    args: dict[str, Any],
    method: str,
    path: str,
    query: dict[str, str],
    body: Any,
) -> None:
    route = respx.route().mock(return_value=httpx.Response(200, json={"ok": True}))
    tool(name).invoke(args)
    request = route.calls.last.request
    assert request.method == method
    assert request.url.raw_path.split(b"?")[0].decode() == "/v1" + path
    assert dict(request.url.params) == query
    assert (json.loads(request.content) if request.content else None) == body


@respx.mock
def test_batch_results_reads_json_lines_and_the_cursor_header() -> None:
    respx.get(f"{API}/batch/j1/results").mock(
        return_value=httpx.Response(
            200, text='{"seq":0}\n{"seq":1}\n', headers={"x-next-cursor": "31"}
        )
    )
    out = json.loads(tool("spicrawl_batch_results").invoke({"job_id": "j1"}))
    assert out == {"next_cursor": "31", "results": [{"seq": 0}, {"seq": 1}]}


@respx.mock
def test_crawl_pages_content_is_capped() -> None:
    page = {"url": "https://a.test", "content": "x" * 20_001}
    respx.get(f"{API}/crawl/c1/pages").mock(
        return_value=httpx.Response(200, json={"data": [page], "next_cursor": None})
    )
    out = json.loads(tool("spicrawl_crawl_pages").invoke({"crawl_id": "c1"}))
    assert out["data"][0]["content_truncated"] is True
    assert len(out["data"][0]["content"]) == 20_000


@respx.mock
def test_delete_with_an_empty_answer() -> None:
    respx.delete(f"{API}/webhooks/w1").mock(return_value=httpx.Response(204))
    out = tool("spicrawl_webhook_delete").invoke({"webhook_id": "w1"})
    assert json.loads(out) == {"deleted": True, "webhook_id": "w1"}


@respx.mock
def test_review_finds_the_latest_change() -> None:
    respx.get(f"{API}/monitors/m1/changes").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "e1"}]})
    )
    review = respx.post(f"{API}/monitors/m1/changes/e1/review").mock(
        return_value=httpx.Response(200, json={})
    )
    tool("spicrawl_monitor_review").invoke({"monitor_id": "m1"})
    assert review.called


@respx.mock
async def test_browser_connect_url_and_ainvoke() -> None:
    respx.post(f"{API}/browser/token").mock(
        return_value=httpx.Response(200, json={"path": "/v1/browser?token=t"})
    )
    out = json.loads(await tool("spicrawl_browser_connect_url").ainvoke({}))
    assert out["url"] == "wss://api.spicrawl.com/v1/browser?token=t"


@respx.mock
def test_errors_come_back_as_text() -> None:
    respx.get(f"{API}/usage/summary").mock(
        return_value=httpx.Response(
            403,
            json={"code": "ERR::AUTH::INSUFFICIENT_SCOPE", "detail": "Needs read."},
            headers={"content-type": "application/problem+json"},
        )
    )
    out = tool("spicrawl_usage_summary").invoke({})
    assert out == "ERR::AUTH::INSUFFICIENT_SCOPE: Needs read."


def test_dot_ids_are_refused() -> None:
    assert "not an id" in tool("spicrawl_batch_status").invoke({"job_id": ".."})
