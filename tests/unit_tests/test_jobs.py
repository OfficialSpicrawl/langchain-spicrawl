import json
from typing import Any

import httpx
import pytest
import respx
from langchain_core.messages import ToolMessage
from langchain_tests.unit_tests import ToolsUnitTests
from pydantic import ValidationError

from langchain_spicrawl import SpicrawlError, SpicrawlJobSearchTool, SpicrawlJobsLoader
from langchain_spicrawl._client import SpicrawlClient

API = "https://api.spicrawl.com/v1/jobs/search"
DASH = " — "

JOB: dict[str, Any] = {
    "id": "job_1",
    "platform": "greenhouse",
    "title": "UI/UX Designer",
    "company": "Acme",
    "company_url": "https://acme.test",
    "url": "https://acme.test/jobs/1",
    "apply_url": "https://boards.greenhouse.io/acme/jobs/1",
    "location": "Remote (EU)",
    "country": None,
    "workplace": "remote",
    "seniority": "mid",
    "employment_type": "full_time",
    "skills": ["figma"],
    "visa_sponsorship": False,
    "salary": None,
    "posted_at": "2026-12-01T10:00:00Z",
    "status": "open",
    "description": "Design delightful things.",
    "contact_lookup_source": "company_site",
    "people": [{"name": "Jane Doe", "email": "jane@acme.test"}],
}
JOB_2: dict[str, Any] = {
    "id": "job_2",
    "platform": "lever",
    "title": "Product Designer",
    "company": "Beta",
    "url": "https://jobs.lever.co/beta/2",
    "apply_url": None,
    "location": None,
    "workplace": None,
    "people": [],
}


def ok(jobs: list[dict[str, Any]], next_cursor: str | None = None, **extra: Any) -> httpx.Response:
    body: dict[str, Any] = {"jobs": jobs, "credits_used": 2, **extra}
    if next_cursor:
        body["next_cursor"] = next_cursor
    return httpx.Response(200, json=body)


def problem(code: str, status: int, *, retryable: bool, **extra: object) -> httpx.Response:
    body = {"code": code, "status": status, "retryable": retryable, "detail": "It broke.", **extra}
    return httpx.Response(status, json=body, headers={"content-type": "application/problem+json"})


def sent(route: respx.Route, call: int = -1) -> dict[str, Any]:
    body: dict[str, Any] = json.loads(route.calls[call].request.content)
    return body


ERRORS = [
    ("ERR::REQUEST::MISSING_PARAMETER", 400),
    ("ERR::AUTH::INVALID_KEY", 401),
    ("ERR::LIMIT::QUOTA_EXCEEDED", 402),
    ("ERR::LIMIT::DAILY_LIMIT_EXCEEDED", 429),
    ("ERR::INTERNAL::UNEXPECTED", 500),
]


# --- client ---------------------------------------------------------------------------------


@respx.mock
def test_client_jobs_search_sends_only_set_fields() -> None:
    route = respx.post(API).mock(return_value=ok([JOB], "c2"))
    body = SpicrawlClient("spicrawl_test_unit").jobs_search(
        {
            "title": "designer",
            "region": "",
            "country": None,
            "workplace": ["remote"],
            "skills": [],
            "visa_sponsorship": False,
            "salary_min": 0,
            "limit": 50,
            "cursor": None,
        }
    )

    assert body["jobs"] == [JOB]
    assert body["next_cursor"] == "c2"
    # None, "" and [] are dropped; False and 0 are real values and are kept
    assert sent(route) == {
        "title": "designer",
        "workplace": ["remote"],
        "visa_sponsorship": False,
        "salary_min": 0,
        "limit": 50,
    }
    req = route.calls.last.request
    assert req.headers["authorization"] == "Bearer spicrawl_test_unit"
    assert req.headers["accept"] == "application/json"
    assert req.headers["user-agent"].startswith("langchain-spicrawl/")


@respx.mock
async def test_client_ajobs_search_sends_only_set_fields() -> None:
    route = respx.post(API).mock(return_value=ok([JOB]))
    body = await SpicrawlClient("spicrawl_test_unit").ajobs_search(
        {"title": "designer", "region": "", "seniority": [], "cursor": None}
    )
    assert body["jobs"] == [JOB]
    assert sent(route) == {"title": "designer", "limit": 25}


@pytest.mark.parametrize(("code", "status"), ERRORS)
@respx.mock
def test_client_jobs_search_errors_raise_with_code(code: str, status: int) -> None:
    route = respx.post(API).mock(
        return_value=problem(code, status, retryable=False, request_id="01REQ")
    )
    with pytest.raises(SpicrawlError) as info:
        SpicrawlClient("spicrawl_test_unit").jobs_search({"title": "designer"})
    assert info.value.code == code
    assert info.value.status == status
    assert info.value.request_id == "01REQ"
    assert route.call_count == 1  # not retryable: asked once


@pytest.mark.parametrize(("code", "status"), ERRORS)
@respx.mock
async def test_client_ajobs_search_errors_raise_with_code(code: str, status: int) -> None:
    route = respx.post(API).mock(return_value=problem(code, status, retryable=False))
    with pytest.raises(SpicrawlError) as info:
        await SpicrawlClient("spicrawl_test_unit").ajobs_search({"title": "designer"})
    assert info.value.code == code
    assert info.value.status == status
    assert route.call_count == 1


@respx.mock
def test_client_jobs_search_non_problem_5xx_raises_status() -> None:
    respx.post(API).mock(return_value=httpx.Response(503, text="<html>bad gateway</html>"))
    with pytest.raises(SpicrawlError) as info:
        SpicrawlClient("spicrawl_test_unit").jobs_search({"title": "designer"})
    assert info.value.code is None
    assert info.value.status == 503


@respx.mock
def test_client_jobs_search_retries_retryable_then_succeeds() -> None:
    route = respx.post(API).mock(
        side_effect=[
            problem("ERR::LIMIT::RATE_LIMITED", 429, retryable=True, retry_after_seconds=0),
            problem("ERR::UPSTREAM::TIMEOUT", 504, retryable=True),
            ok([JOB]),
        ]
    )
    body = SpicrawlClient("spicrawl_test_unit", max_retries=2).jobs_search({"title": "designer"})
    assert route.call_count == 3
    assert body["jobs"] == [JOB]


@respx.mock
async def test_client_ajobs_search_retries_retryable_then_succeeds() -> None:
    route = respx.post(API).mock(
        side_effect=[
            problem("ERR::LIMIT::RATE_LIMITED", 429, retryable=True, retry_after_seconds=1),
            ok([JOB]),
        ]
    )
    body = await SpicrawlClient("spicrawl_test_unit").ajobs_search({"title": "designer"})
    assert route.call_count == 2
    assert body["jobs"] == [JOB]


@respx.mock
def test_client_jobs_search_retries_stop_at_max_retries() -> None:
    route = respx.post(API).mock(
        return_value=problem("ERR::UPSTREAM::TIMEOUT", 504, retryable=True)
    )
    with pytest.raises(SpicrawlError, match="TIMEOUT"):
        SpicrawlClient("spicrawl_test_unit", max_retries=1).jobs_search({"title": "designer"})
    assert route.call_count == 2


@respx.mock
def test_client_jobs_search_long_retry_after_is_raised_not_waited() -> None:
    route = respx.post(API).mock(
        return_value=problem(
            "ERR::LIMIT::RATE_LIMITED", 429, retryable=True, retry_after_seconds=3600
        )
    )
    with pytest.raises(SpicrawlError) as info:
        SpicrawlClient("spicrawl_test_unit").jobs_search({"title": "designer"})
    assert info.value.retry_after == 3600
    assert route.call_count == 1


@respx.mock
def test_client_jobs_search_dropped_connection_is_not_retried() -> None:
    route = respx.post(API).mock(side_effect=httpx.ConnectError("refused"))
    with pytest.raises(SpicrawlError) as info:
        SpicrawlClient("spicrawl_test_unit").jobs_search({"title": "designer"})
    assert info.value.code == "CONNECTION"
    assert route.call_count == 1


@respx.mock
async def test_client_ajobs_search_dropped_connection_is_not_retried() -> None:
    route = respx.post(API).mock(side_effect=httpx.ReadTimeout("timed out"))
    with pytest.raises(SpicrawlError) as info:
        await SpicrawlClient("spicrawl_test_unit").ajobs_search({"title": "designer"})
    assert info.value.code == "CONNECTION"
    assert route.call_count == 1


@respx.mock
def test_client_jobs_search_non_json_success_raises() -> None:
    respx.post(API).mock(
        return_value=httpx.Response(200, text="not json", headers={"x-request-id": "01X"})
    )
    with pytest.raises(SpicrawlError, match="not JSON") as info:
        SpicrawlClient("spicrawl_test_unit").jobs_search({"title": "designer"})
    assert info.value.status == 200
    assert info.value.request_id == "01X"


# --- tool -----------------------------------------------------------------------------------


class TestSpicrawlJobSearchToolUnit(ToolsUnitTests):
    @property
    def tool_constructor(self) -> type[SpicrawlJobSearchTool]:
        return SpicrawlJobSearchTool

    @property
    def tool_constructor_params(self) -> dict[str, Any]:
        return {"api_key": "spicrawl_test_unit"}

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"title": "ui ux designer", "workplace": ["remote"], "limit": 10}

    @property
    def init_from_env_params(self) -> tuple[dict[str, str], dict[str, Any], dict[str, Any]]:
        return {"SPICRAWL_API_KEY": "spicrawl_test_env"}, {}, {"api_key": "spicrawl_test_env"}


def test_tool_name_and_description_point_models_at_it() -> None:
    tool = SpicrawlJobSearchTool()
    assert tool.name == "spicrawl_jobs_search"
    assert "not spicrawl_scrape" in tool.description
    assert '["remote"]' in tool.description
    assert "find_contacts" not in tool.args


@respx.mock
def test_tool_sends_only_set_fields_and_never_find_contacts() -> None:
    route = respx.post(API).mock(return_value=ok([JOB]))
    SpicrawlJobSearchTool().invoke(
        {
            "title": "designer",
            "region": "",
            "workplace": ["remote", "hybrid"],
            "skills": [],
            "seniority": ["senior"],
            "employment_type": ["full_time"],
            "posted_within": "7d",
            "visa_sponsorship": True,
            "salary_min": 120000,
            "salary_currency": "USD",
            "limit": 50,
            "cursor": None,
            "find_contacts": True,  # not a tool input: dropped before the request
        }
    )
    assert sent(route) == {
        "title": "designer",
        "workplace": ["remote", "hybrid"],
        "seniority": ["senior"],
        "employment_type": ["full_time"],
        "posted_within": "7d",
        "visa_sponsorship": True,
        "salary_min": 120000,
        "salary_currency": "USD",
        "limit": 50,
    }


@pytest.mark.parametrize(
    "args",
    [
        {"title": "designer", "limit": 0},
        {"title": "designer", "limit": 51},
        {"title": "designer", "workplace": ["office"]},
        {"title": "designer", "seniority": ["junior"]},
        {"title": "designer", "employment_type": ["freelance"]},
    ],
)
@respx.mock(assert_all_called=False)
def test_tool_rejects_bad_args_before_any_request(args: dict[str, Any]) -> None:
    route = respx.post(API).mock(return_value=ok([JOB]))
    with pytest.raises(ValidationError):
        SpicrawlJobSearchTool().invoke(args)
    assert not route.called


@pytest.mark.parametrize("limit", [1, 50])
@respx.mock
def test_tool_accepts_limit_bounds(limit: int) -> None:
    route = respx.post(API).mock(return_value=ok([JOB]))
    SpicrawlJobSearchTool().invoke({"title": "designer", "limit": limit})
    assert sent(route)["limit"] == limit


@respx.mock
def test_tool_output_one_line_per_posting_then_cursor_and_credits() -> None:
    respx.post(API).mock(return_value=ok([JOB, JOB_2], "eyJuZXh0"))
    out = SpicrawlJobSearchTool().invoke({"title": "designer"})
    assert out.split("\n") == [
        DASH.join(
            [
                "UI/UX Designer",
                "Acme",
                "Remote (EU)",
                "remote",
                "https://boards.greenhouse.io/acme/jobs/1",
            ]
        ),
        # no apply_url: falls back to url; missing values are "-"
        DASH.join(["Product Designer", "Beta", "-", "-", "https://jobs.lever.co/beta/2"]),
        "next_cursor: eyJuZXh0",
        "credits used: 2",
    ]
    # contact data never reaches the model
    assert "Jane" not in out
    assert "jane@acme.test" not in out


@respx.mock
def test_tool_output_without_next_cursor_has_no_cursor_line() -> None:
    respx.post(API).mock(return_value=ok([JOB]))
    out = SpicrawlJobSearchTool().invoke({"title": "designer"})
    assert "next_cursor" not in out
    assert out.endswith("\ncredits used: 2")


@respx.mock
def test_tool_output_no_match() -> None:
    respx.post(API).mock(return_value=ok([]))
    out = SpicrawlJobSearchTool().invoke({"title": "designer"})
    assert out == "No postings matched.\ncredits used: 2"


@respx.mock
def test_tool_output_no_match_with_date_filter_hint() -> None:
    respx.post(API).mock(return_value=ok([], matches_without_date_filters=True))
    out = SpicrawlJobSearchTool().invoke({"title": "designer", "posted_within": "1d"})
    assert out == (
        "No postings matched.\n"
        "Matches exist without the date filters: drop posted_within.\n"
        "credits used: 2"
    )


@respx.mock
def test_tool_output_credits_default_to_zero() -> None:
    respx.post(API).mock(return_value=httpx.Response(200, json={"jobs": []}))
    assert SpicrawlJobSearchTool().invoke({"title": "x"}).endswith("credits used: 0")


@respx.mock
def test_tool_call_returns_tool_message() -> None:
    respx.post(API).mock(return_value=ok([JOB]))
    tool = SpicrawlJobSearchTool()
    msg = tool.invoke(
        {"args": {"title": "designer"}, "id": "1", "name": tool.name, "type": "tool_call"}
    )
    assert isinstance(msg, ToolMessage)
    assert isinstance(msg.content, str)
    assert msg.content.startswith("UI/UX Designer")


@pytest.mark.parametrize(("code", "status"), ERRORS)
@respx.mock
def test_tool_errors_come_back_as_text(code: str, status: int) -> None:
    route = respx.post(API).mock(return_value=problem(code, status, retryable=False))
    out = SpicrawlJobSearchTool().invoke({"title": "designer"})
    assert out == f"{code}: It broke."
    assert route.call_count == 1


@respx.mock
async def test_tool_ainvoke() -> None:
    route = respx.post(API).mock(return_value=ok([JOB], "c2"))
    out = await SpicrawlJobSearchTool().ainvoke({"title": "designer", "skills": []})
    assert out.startswith("UI/UX Designer")
    assert "next_cursor: c2" in out
    assert sent(route) == {"title": "designer", "limit": 25}


@respx.mock
async def test_tool_ainvoke_error_text() -> None:
    respx.post(API).mock(
        return_value=problem("ERR::LIMIT::DAILY_LIMIT_EXCEEDED", 429, retryable=False)
    )
    out = await SpicrawlJobSearchTool().ainvoke({"title": "designer"})
    assert out.startswith("ERR::LIMIT::DAILY_LIMIT_EXCEEDED")


async def test_tool_ainvoke_rejects_bad_args() -> None:
    with respx.mock(assert_all_called=False) as mock:
        route = mock.post(API).mock(return_value=ok([JOB]))
        with pytest.raises(ValidationError):
            await SpicrawlJobSearchTool().ainvoke({"title": "designer", "limit": 51})
        assert not route.called


def test_tool_api_key_is_secret() -> None:
    tool = SpicrawlJobSearchTool(api_key="spicrawl_test_secret")
    assert "spicrawl_test_secret" not in repr(tool)
    assert "spicrawl_test_secret" not in str(tool.model_dump())


def test_tool_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SPICRAWL_API_KEY")
    with pytest.raises(ValueError, match="SPICRAWL_API_KEY"):
        SpicrawlJobSearchTool()


# --- loader ---------------------------------------------------------------------------------


@respx.mock
def test_loader_one_document_per_posting() -> None:
    route = respx.post(API).mock(return_value=ok([JOB, JOB_2]))
    docs = SpicrawlJobsLoader(title="designer", workplace=["remote"]).load()

    assert len(docs) == 2
    assert docs[0].page_content == "UI/UX Designer\nAcme\nRemote (EU)"
    assert docs[1].page_content == "Product Designer\nBeta"  # no location: line omitted
    assert docs[0].metadata == {
        "id": "job_1",
        "platform": "greenhouse",
        "title": "UI/UX Designer",
        "company": "Acme",
        "company_url": "https://acme.test",
        "url": "https://acme.test/jobs/1",
        "apply_url": "https://boards.greenhouse.io/acme/jobs/1",
        "location": "Remote (EU)",
        "workplace": "remote",
        "seniority": "mid",
        "employment_type": "full_time",
        "skills": ["figma"],
        "visa_sponsorship": False,
        "posted_at": "2026-12-01T10:00:00Z",
        "status": "open",
    }
    for doc in docs:
        for key in ("people", "contact_lookup_source", "description"):
            assert key not in doc.metadata
        assert None not in doc.metadata.values()
    assert sent(route) == {
        "title": "designer",
        "workplace": ["remote"],
        "limit": 25,
        "include_description": False,
    }


@respx.mock
def test_loader_sends_every_set_filter_and_never_find_contacts() -> None:
    route = respx.post(API).mock(return_value=ok([]))
    SpicrawlJobsLoader(
        title="engineer",
        region="Berlin",
        country="DE",
        workplace=["hybrid"],
        posted_within="7d",
        skills=["go"],
        seniority=["senior"],
        employment_type=["contract"],
        visa_sponsorship=True,
        salary_min=100000,
        salary_currency="EUR",
        limit=50,
        include_description=True,
    ).load()
    body = sent(route)
    assert body == {
        "title": "engineer",
        "region": "Berlin",
        "country": "DE",
        "workplace": ["hybrid"],
        "posted_within": "7d",
        "skills": ["go"],
        "seniority": ["senior"],
        "employment_type": ["contract"],
        "visa_sponsorship": True,
        "salary_min": 100000,
        "salary_currency": "EUR",
        "limit": 50,
        "include_description": True,
    }
    assert "find_contacts" not in body
    assert "cursor" not in body


@respx.mock
def test_loader_drops_empty_values() -> None:
    route = respx.post(API).mock(return_value=ok([]))
    SpicrawlJobsLoader(title="designer", region="", skills=[], seniority=None).load()
    assert sent(route) == {"title": "designer", "limit": 25, "include_description": False}


@respx.mock
def test_loader_include_description_adds_it_to_page_content_only() -> None:
    respx.post(API).mock(return_value=ok([JOB]))
    docs = SpicrawlJobsLoader(title="designer", include_description=True).load()
    assert docs[0].page_content == "UI/UX Designer\nAcme\nRemote (EU)\nDesign delightful things."
    assert "description" not in docs[0].metadata


@respx.mock
def test_loader_defaults_to_one_page_even_with_next_cursor() -> None:
    route = respx.post(API).mock(return_value=ok([JOB], "c2"))
    docs = SpicrawlJobsLoader(title="designer").load()
    assert route.call_count == 1
    assert len(docs) == 1


@respx.mock
def test_loader_max_pages_below_one_still_makes_one_request() -> None:
    route = respx.post(API).mock(return_value=ok([JOB], "c2"))
    SpicrawlJobsLoader(title="designer", max_pages=0).load()
    assert route.call_count == 1


@respx.mock
def test_loader_follows_next_cursor_up_to_max_pages_keeping_params() -> None:
    route = respx.post(API).mock(side_effect=[ok([JOB], "c2"), ok([JOB_2], "c3"), ok([JOB], "c4")])
    docs = SpicrawlJobsLoader(title="designer", workplace=["remote"], limit=1, max_pages=2).load()

    assert route.call_count == 2
    assert [d.metadata["id"] for d in docs] == ["job_1", "job_2"]
    first, second = sent(route, 0), sent(route, 1)
    assert "cursor" not in first
    assert second == {**first, "cursor": "c2"}


@respx.mock
def test_loader_stops_when_there_is_no_next_cursor() -> None:
    route = respx.post(API).mock(side_effect=[ok([JOB], "c2"), ok([JOB_2]), ok([JOB], "c9")])
    docs = SpicrawlJobsLoader(title="designer", max_pages=5).load()
    assert route.call_count == 2
    assert len(docs) == 2


@respx.mock
def test_loader_empty_page_yields_nothing() -> None:
    route = respx.post(API).mock(return_value=ok([]))
    assert SpicrawlJobsLoader(title="designer", max_pages=3).load() == []
    assert route.call_count == 1


@respx.mock
def test_lazy_load_daily_limit_mid_load_raises_after_earlier_documents() -> None:
    route = respx.post(API).mock(
        side_effect=[
            ok([JOB, JOB_2], "c2"),
            problem("ERR::LIMIT::DAILY_LIMIT_EXCEEDED", 429, retryable=False),
        ]
    )
    seen: list[str] = []
    with pytest.raises(SpicrawlError) as info:
        for doc in SpicrawlJobsLoader(title="designer", max_pages=3).lazy_load():
            seen.append(doc.metadata["id"])
    assert seen == ["job_1", "job_2"]
    assert info.value.code == "ERR::LIMIT::DAILY_LIMIT_EXCEEDED"
    assert info.value.status == 429
    assert route.call_count == 2  # not retryable: not asked again


@respx.mock
async def test_alazy_load_daily_limit_mid_load_raises_after_earlier_documents() -> None:
    route = respx.post(API).mock(
        side_effect=[
            ok([JOB], "c2"),
            problem("ERR::LIMIT::DAILY_LIMIT_EXCEEDED", 429, retryable=False),
        ]
    )
    seen: list[str] = []
    with pytest.raises(SpicrawlError) as info:
        async for doc in SpicrawlJobsLoader(title="designer", max_pages=3).alazy_load():
            seen.append(doc.metadata["id"])
    assert seen == ["job_1"]
    assert info.value.code == "ERR::LIMIT::DAILY_LIMIT_EXCEEDED"
    assert route.call_count == 2


@pytest.mark.parametrize(("code", "status"), ERRORS)
@respx.mock
def test_loader_errors_raise_with_code(code: str, status: int) -> None:
    respx.post(API).mock(return_value=problem(code, status, retryable=False))
    with pytest.raises(SpicrawlError) as info:
        SpicrawlJobsLoader(title="designer").load()
    assert info.value.code == code
    assert info.value.status == status


@respx.mock
def test_loader_retries_retryable_error() -> None:
    route = respx.post(API).mock(
        side_effect=[
            problem("ERR::LIMIT::RATE_LIMITED", 429, retryable=True, retry_after_seconds=0),
            ok([JOB]),
        ]
    )
    docs = SpicrawlJobsLoader(title="designer").load()
    assert route.call_count == 2
    assert len(docs) == 1


@respx.mock
async def test_aload_follows_cursor_and_respects_max_pages() -> None:
    route = respx.post(API).mock(side_effect=[ok([JOB], "c2"), ok([JOB_2], "c3")])
    docs = await SpicrawlJobsLoader(title="designer", max_pages=2).aload()
    assert [d.metadata["id"] for d in docs] == ["job_1", "job_2"]
    assert route.call_count == 2
    assert sent(route, 1)["cursor"] == "c2"


@respx.mock
async def test_alazy_load_stops_without_next_cursor() -> None:
    route = respx.post(API).mock(return_value=ok([JOB]))
    docs = [d async for d in SpicrawlJobsLoader(title="designer", max_pages=4).alazy_load()]
    assert len(docs) == 1
    assert route.call_count == 1


@respx.mock
def test_loader_base_url_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SPICRAWL_BASE_URL", "https://api.example.test/")
    route = respx.post("https://api.example.test/v1/jobs/search").mock(return_value=ok([]))
    SpicrawlJobsLoader(title="designer").load()
    assert route.called


def test_loader_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SPICRAWL_API_KEY")
    with pytest.raises(ValueError, match="SPICRAWL_API_KEY"):
        SpicrawlJobsLoader(title="designer")


@respx.mock
def test_loader_uses_explicit_api_key() -> None:
    route = respx.post(API).mock(return_value=ok([]))
    SpicrawlJobsLoader(title="designer", api_key="spicrawl_test_explicit").load()
    assert route.calls.last.request.headers["authorization"] == "Bearer spicrawl_test_explicit"
