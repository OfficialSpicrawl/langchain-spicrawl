import json
from typing import Any

import httpx
import pytest
import respx
from langchain_core.messages import ToolMessage
from langchain_tests.unit_tests import ToolsUnitTests
from pydantic import ValidationError

from langchain_spicrawl import SpicrawlBrandTool, SpicrawlError
from langchain_spicrawl._client import SpicrawlClient

API = "https://api.spicrawl.com/v1/brand"
BRAND: dict[str, Any] = {
    "url": "https://example.com",
    "final_url": "https://example.com/",
    "logos": [{"url": "https://example.com/logo.svg", "type": "svg"}],
    "colors": [{"hex": "#0055ff", "role": "primary"}],
    "warnings": [],
}


def problem(code: str, status: int, *, retryable: bool, **extra: object) -> httpx.Response:
    body = {"code": code, "status": status, "retryable": retryable, "detail": "It broke.", **extra}
    return httpx.Response(status, json=body, headers={"content-type": "application/problem+json"})


def sent(route: respx.Route) -> dict[str, Any]:
    body: dict[str, Any] = json.loads(route.calls.last.request.content)
    return body


ERRORS = [
    ("ERR::REQUEST::INVALID_PARAMETER", 400),
    ("ERR::AUTH::INVALID_KEY", 401),
    ("ERR::LIMIT::QUOTA_EXCEEDED", 402),
    ("ERR::LIMIT::RATE_LIMITED", 429),
    ("ERR::UPSTREAM::CHALLENGE", 502),
]


# --- client ---------------------------------------------------------------------------------


@respx.mock
def test_client_brand_sends_url_and_include() -> None:
    route = respx.post(API).mock(return_value=httpx.Response(200, json=BRAND))
    body = SpicrawlClient("spicrawl_test_unit").brand("https://example.com", ["logos", "colors"])
    assert body == BRAND
    assert sent(route) == {"url": "https://example.com", "include": ["logos", "colors"]}
    req = route.calls.last.request
    assert req.headers["authorization"] == "Bearer spicrawl_test_unit"
    assert req.headers["accept"] == "application/json"


@pytest.mark.parametrize("include", [None, []])
@respx.mock
def test_client_brand_drops_unset_include(include: list[str] | None) -> None:
    route = respx.post(API).mock(return_value=httpx.Response(200, json=BRAND))
    SpicrawlClient("spicrawl_test_unit").brand("https://example.com", include)
    assert sent(route) == {"url": "https://example.com"}


@respx.mock
async def test_client_abrand_sends_url_and_include() -> None:
    route = respx.post(API).mock(return_value=httpx.Response(200, json=BRAND))
    body = await SpicrawlClient("spicrawl_test_unit").abrand("https://example.com", ["fonts"])
    assert body == BRAND
    assert sent(route) == {"url": "https://example.com", "include": ["fonts"]}


@pytest.mark.parametrize(("code", "status"), ERRORS)
@respx.mock
def test_client_brand_errors_raise_with_code(code: str, status: int) -> None:
    route = respx.post(API).mock(return_value=problem(code, status, retryable=False))
    with pytest.raises(SpicrawlError) as info:
        SpicrawlClient("spicrawl_test_unit").brand("https://example.com")
    assert info.value.code == code
    assert info.value.status == status
    assert route.call_count == 1


@pytest.mark.parametrize(("code", "status"), ERRORS)
@respx.mock
async def test_client_abrand_errors_raise_with_code(code: str, status: int) -> None:
    route = respx.post(API).mock(return_value=problem(code, status, retryable=False))
    with pytest.raises(SpicrawlError) as info:
        await SpicrawlClient("spicrawl_test_unit").abrand("https://example.com")
    assert info.value.code == code
    assert route.call_count == 1


@respx.mock
def test_client_brand_retries_retryable_then_succeeds() -> None:
    route = respx.post(API).mock(
        side_effect=[
            problem("ERR::LIMIT::CONCURRENCY_EXCEEDED", 429, retryable=True, retry_after_seconds=0),
            httpx.Response(200, json=BRAND),
        ]
    )
    assert SpicrawlClient("spicrawl_test_unit").brand("https://example.com") == BRAND
    assert route.call_count == 2


@respx.mock
async def test_client_abrand_retries_stop_at_max_retries() -> None:
    route = respx.post(API).mock(
        return_value=problem("ERR::UPSTREAM::TIMEOUT", 504, retryable=True)
    )
    with pytest.raises(SpicrawlError, match="TIMEOUT"):
        await SpicrawlClient("spicrawl_test_unit", max_retries=1).abrand("https://example.com")
    assert route.call_count == 2


@respx.mock
def test_client_brand_dropped_connection_is_not_retried() -> None:
    route = respx.post(API).mock(side_effect=httpx.ReadTimeout("timed out"))
    with pytest.raises(SpicrawlError) as info:
        SpicrawlClient("spicrawl_test_unit").brand("https://example.com")
    assert info.value.code == "CONNECTION"
    assert route.call_count == 1


# --- tool -----------------------------------------------------------------------------------


class TestSpicrawlBrandToolUnit(ToolsUnitTests):
    @property
    def tool_constructor(self) -> type[SpicrawlBrandTool]:
        return SpicrawlBrandTool

    @property
    def tool_constructor_params(self) -> dict[str, Any]:
        return {"api_key": "spicrawl_test_unit"}

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"url": "https://example.com", "include": ["logos", "colors"]}

    @property
    def init_from_env_params(self) -> tuple[dict[str, str], dict[str, Any], dict[str, Any]]:
        return {"SPICRAWL_API_KEY": "spicrawl_test_env"}, {}, {"api_key": "spicrawl_test_env"}


@respx.mock
def test_tool_returns_json_string_and_sends_include() -> None:
    route = respx.post(API).mock(return_value=httpx.Response(200, json=BRAND))
    tool = SpicrawlBrandTool()
    out = tool.invoke({"url": "https://example.com", "include": ["logos", "colors"]})

    assert tool.name == "spicrawl_brand"
    assert isinstance(out, str)
    assert json.loads(out) == BRAND
    assert sent(route) == {"url": "https://example.com", "include": ["logos", "colors"]}


@respx.mock
def test_tool_without_include_asks_for_everything() -> None:
    route = respx.post(API).mock(return_value=httpx.Response(200, json=BRAND))
    SpicrawlBrandTool().invoke({"url": "https://example.com"})
    assert sent(route) == {"url": "https://example.com"}


@pytest.mark.parametrize(
    "args",
    [
        {"url": "https://example.com", "include": ["logo"]},
        {"url": "https://example.com", "include": ["screenshot"]},
        {"include": ["logos"]},
    ],
)
@respx.mock(assert_all_called=False)
def test_tool_rejects_bad_args_before_any_request(args: dict[str, Any]) -> None:
    route = respx.post(API).mock(return_value=httpx.Response(200, json=BRAND))
    with pytest.raises(ValidationError):
        SpicrawlBrandTool().invoke(args)
    assert not route.called


@respx.mock
def test_tool_call_returns_tool_message() -> None:
    respx.post(API).mock(return_value=httpx.Response(200, json=BRAND))
    tool = SpicrawlBrandTool()
    msg = tool.invoke(
        {"args": {"url": "https://example.com"}, "id": "1", "name": tool.name, "type": "tool_call"}
    )
    assert isinstance(msg, ToolMessage)
    assert isinstance(msg.content, str)
    assert json.loads(msg.content) == BRAND


@pytest.mark.parametrize(("code", "status"), ERRORS)
@respx.mock
def test_tool_errors_come_back_as_text(code: str, status: int) -> None:
    respx.post(API).mock(return_value=problem(code, status, retryable=False))
    out = SpicrawlBrandTool().invoke({"url": "https://example.com"})
    assert out == f"{code}: It broke."


@respx.mock
async def test_tool_ainvoke() -> None:
    route = respx.post(API).mock(return_value=httpx.Response(200, json=BRAND))
    out = await SpicrawlBrandTool().ainvoke({"url": "https://example.com", "include": ["colors"]})
    assert json.loads(out) == BRAND
    assert sent(route) == {"url": "https://example.com", "include": ["colors"]}


@respx.mock
async def test_tool_ainvoke_error_text() -> None:
    respx.post(API).mock(
        return_value=problem("ERR::AUTH::INVALID_KEY", 401, retryable=False)
    )
    out = await SpicrawlBrandTool().ainvoke({"url": "https://example.com"})
    assert out.startswith("ERR::AUTH::INVALID_KEY")


def test_tool_api_key_is_secret() -> None:
    tool = SpicrawlBrandTool(api_key="spicrawl_test_secret")
    assert "spicrawl_test_secret" not in repr(tool)
    assert "spicrawl_test_secret" not in str(tool.model_dump())


def test_tool_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SPICRAWL_API_KEY")
    with pytest.raises(ValueError, match="SPICRAWL_API_KEY"):
        SpicrawlBrandTool()
