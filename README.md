# langchain-spicrawl

[LangChain](https://docs.langchain.com) integration for [Spicrawl](https://docs.spicrawl.com), a web
scraping API that returns any URL as clean markdown, rendering JavaScript when the page needs it.

This package provides:

| Component | Class | Use it to |
|---|---|---|
| Document loader | `SpicrawlLoader` | Turn URLs into `Document` objects (markdown content plus metadata) for RAG and indexing |
| Tool | `SpicrawlScrapeTool` | Let an agent open a URL and read it |
| Tool | `SpicrawlJobSearchTool` | Let an agent search job postings (remote, region, skills, salary, ...) |
| Tool | `SpicrawlBrandTool` | Let an agent get a site's logos, colors, fonts and social links |
| Document loader | `SpicrawlJobsLoader` | Turn job-search results into `Document` objects, one per posting |
| Tool | `SpicrawlMapTool` | Let an agent list a site's URLs |
| Tool | `SpicrawlCrawlTool` | Let an agent read several pages of one site |
| Document loader | `SpicrawlCrawlLoader` | Crawl a site into `Document` objects, one per page |
| Toolkit | `SpicrawlToolkit` | Give an agent the whole API: batch, monitors, webhooks, sessions, cloud browser, usage, request log |

## Installation

```bash
pip install -U langchain-spicrawl
```

Create an API key in the [Spicrawl dashboard](https://app.spicrawl.com/dashboard/keys) and export it.
Keys start with `spicrawl_live_` (spends credits) or `spicrawl_test_`.

```bash
export SPICRAWL_API_KEY="spicrawl_live_..."
```

## Document loader

```python
from langchain_spicrawl import SpicrawlLoader

loader = SpicrawlLoader(["https://example.com", "https://example.org"])
docs = loader.load()

print(docs[0].page_content)
# 'Example Domain\n\nThis domain is for use in documentation examples without needing permission. ...'
print(docs[0].metadata)
# {'source': 'https://example.com', 'final_url': 'https://example.com/',
#  'target_status': 200, 'credits_charged': 1, 'engine': 'fetch',
#  'cache_state': 'hit', 'request_id': '01M4QYNXGPFF9VRGS64F0JE092'}
```

`lazy_load()`, `aload()` and `alazy_load()` work too. With no engine options the loader runs `mode=auto`: a plain fetch, then JavaScript rendering,
then a full browser, only when the step before was blocked or empty. A page that loads part of its
content with scripts stays on the fetch, so set `"js_render": True` for it. Any other
`POST /v1/scrape` option goes in `scrape_options`. Browser-only options such as `wait_for`,
`actions` or `screenshot` are refused with 400 unless you also set `"js_render": True`:

```python
loader = SpicrawlLoader(
    "https://example.com/pricing",
    scrape_options={"js_render": True, "wait_for": ".plans", "exclude_tags": ["nav", "footer"]},
    continue_on_failure=True,  # log and skip a URL that fails instead of raising
)
```

### Index pages for RAG

```python
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

docs = SpicrawlLoader(["https://example.com/docs/intro", "https://example.com/docs/api"]).load()
chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100).split_documents(docs)
store = InMemoryVectorStore.from_documents(chunks, OpenAIEmbeddings())
print(store.similarity_search("How do I authenticate?", k=3))
```

### Loader parameters

| Parameter | Default | Meaning |
|---|---|---|
| `urls` | required | One URL or a list of URLs. Scraped one after the other, in order. |
| `api_key` | `$SPICRAWL_API_KEY` | Spicrawl API key. |
| `base_url` | `$SPICRAWL_BASE_URL` or `https://api.spicrawl.com` | API base URL. |
| `scrape_options` | `{}` | Extra [`POST /v1/scrape`](https://docs.spicrawl.com/api-reference/scrape/scrape-post) fields sent with every URL. `response_format` is always `markdown`. |
| `continue_on_failure` | `False` | Skip failed URLs (logged as warnings) instead of raising. |
| `timeout` | `120` | Seconds to wait for each response. |
| `max_retries` | `2` | Retries of errors the API marks `retryable` (rate limits, timeouts). |

### Metadata

| Key | Value |
|---|---|
| `source` | The URL you passed |
| `title` | First `#` heading in the markdown (omitted when the page has none) |
| `final_url` | URL after redirects |
| `target_status` | The site's HTTP status |
| `credits_charged` | Credits this page cost |
| `engine` | Rendering tier that served the page: `fetch`, `js` or `browser` |
| `cache_state` | `hit`, `miss` or `bypass` |
| `request_id` | Quote it to Spicrawl support, or look it up with `GET /v1/requests/{id}` |

## Agent tool

```python
from langchain.agents import create_agent
from langchain_spicrawl import SpicrawlScrapeTool

tool = SpicrawlScrapeTool(max_chars=20_000)

agent = create_agent("openai:gpt-4.1", tools=[tool])
result = agent.invoke(
    {"messages": [{"role": "user", "content": "Read https://example.com and summarize it."}]}
)
print(result["messages"][-1].content)
```

Call it directly:

```python
tool.invoke({"url": "https://example.com"})
# 'Example Domain\n\nThis domain is for use in documentation examples without needing permission. ...'
```

The model sees the `POST /v1/scrape` options: `url`, `render`, `format` (`markdown`, `text`, `html`,
`json`, `pdf`), `main_content_only`, `include_tags`, `exclude_tags`, `links`, `extract`, `autoparse`,
`screenshot*`, `actions`, `network_capture`, `method`, `body`, `custom_headers`, `session_id`,
`proxy`, `cache`, `wait*` and more. Unless it picks a rendering tier, the call runs `mode=auto`: a plain fetch, then JavaScript
rendering, then a full browser, climbing only when the step before was blocked or empty.
`render=false` forces a plain fetch; `render=true` forces JavaScript rendering, which a page that loads part of its content with scripts needs. The tool sets it itself when `wait_for`, `actions`, `block_resources`, `network_capture` or `scroll_pages` is given and `render` is not.
A `method` other than GET, HEAD or OPTIONS, and `actions` that click or fill, can change state on the
target site. Screenshot and PDF bytes are on `ToolMessage.artifact`, not in the model's context.

You set the rest at construction:

| Parameter | Default | Meaning |
|---|---|---|
| `api_key` | `$SPICRAWL_API_KEY` | Spicrawl API key. Held as a `SecretStr`, never printed. |
| `base_url` | `$SPICRAWL_BASE_URL` or `https://api.spicrawl.com` | API base URL. |
| `scrape_options` | `{}` | Extra `POST /v1/scrape` fields for every call. The model's own arguments win. |
| `max_chars` | `30000` | The page is cut to this length, with a notice, before it reaches the model. |
| `timeout` | `120` | Seconds to wait for each response. |
| `max_retries` | `2` | Retries of errors the API marks `retryable`. |

Failures (a blocked page, an exhausted credit allowance, a bad key) are returned to the model as the
tool's text output, for example `ERR::LIMIT::QUOTA_EXCEEDED: ...`, so the agent can react instead of
crashing the run.

## Job search

`SpicrawlJobSearchTool` searches Spicrawl's index of open job postings. Tell the model to use it, not
the scrape tool, to find jobs. It returns one line per posting (`title — company — location —
workplace — apply_url`), then `next_cursor: ...` when there are more, and the credits used.

```python
from langchain_spicrawl import SpicrawlJobSearchTool

tool = SpicrawlJobSearchTool()
print(tool.invoke({"title": "ui ux designer", "workplace": ["remote"], "limit": 10}))
# 'UI/UX Designer — Acme — Remote (EU) — remote — https://jobs.acme.com/apply/123
#  ...
#  next_cursor: eyJ...
#  credits used: 2'
```

Arguments: `title`, `region`, `country`, `workplace` (`remote`, `hybrid`, `onsite`), `posted_within`
(`1h`..`72h`, `1d`..`30d`), `skills`, `seniority`, `employment_type`, `visa_sponsorship`,
`salary_min`, `salary_currency`, `limit` (1 to 50) and `cursor`. Remote or work-from-home is
`workplace=["remote"]`. A search costs 2 credits.

`SpicrawlJobsLoader` takes the same filters and makes them `Document`s: `page_content` is the title,
company and location (plus the description with `include_description=True`), `metadata` is the
posting's fields (`apply_url`, `platform`, `workplace`, `skills`, `salary`, `posted_at`, ...).
It follows `next_cursor` for up to `max_pages` requests (default 1).

```python
from langchain_spicrawl import SpicrawlJobsLoader

docs = SpicrawlJobsLoader(
    title="data engineer",
    workplace=["remote"],
    posted_within="7d",
    limit=50,
    max_pages=3,
    include_description=True,
).load()
print(docs[0].metadata["apply_url"])
```

## Brand

`SpicrawlBrandTool` returns a site's identity, logos, icons, colors, fonts, images, videos and social
links as a JSON string. Links only, nothing is downloaded. `include` limits the sections.

```python
from langchain_spicrawl import SpicrawlBrandTool

SpicrawlBrandTool().invoke({"url": "https://example.com", "include": ["logos", "colors"]})
# '{"url": "https://example.com", "final_url": "https://example.com/", "logos": [...], "colors": [...], ...}'
```

A brand call renders the page in a full browser and costs 8 credits.

## Map and crawl

`SpicrawlMapTool` lists a site's URLs (from its sitemaps and the start page's links) without reading
the pages. Arguments: `url`, `limit` (API default 1000, at most 10000), `include_paths`,
`exclude_paths`, `sitemap`, `allow_subdomains`, `render`.

```python
from langchain_spicrawl import SpicrawlMapTool

SpicrawlMapTool().invoke({"url": "https://docs.example.com", "include_paths": ["/docs/*"]})
# 'https://docs.example.com/\nhttps://docs.example.com/docs/intro\n2 of 2 URLs shown\ncredits used: 3'
```

`SpicrawlCrawlTool` follows links from `url` and returns the pages' text. Arguments: `url`, `limit`
(default 10, at most 50), `include_paths`, `exclude_paths`. You set `max_credits` (100), `max_chars`
(30000, shared between the pages), `wait_timeout` (300 seconds) and `scrape_options` when you create
it. The call blocks while the crawl runs.

`SpicrawlCrawlLoader` does the same for indexing, with no output limit:

```python
from langchain_spicrawl import SpicrawlCrawlLoader

docs = SpicrawlCrawlLoader(
    "https://docs.example.com", limit=50, include_paths=["/docs/*"], max_credits=100
).load()
print(docs[0].metadata["source"], docs[0].metadata.get("title"))
```

It takes the [crawl parameters](https://docs.spicrawl.com/guides/crawl) (`limit` defaults to 10),
plus `wait_timeout` (600 seconds), `poll_interval` (2 seconds) and `continue_on_failure`. A crawl that
fails, is cancelled or outlasts `wait_timeout` raises `SpicrawlError` with `code` `CRAWL_FAILED`,
`CRAWL_CANCELLED` or `CRAWL_TIMED_OUT`; with `continue_on_failure=True` the pages it finished are
loaded instead. A crawl that is no longer waited for is cancelled, so it stops spending credits.

Each page costs 1 credit (3 with `js_render`), and `robots.txt` and each sitemap file cost 1.
An organization can run 2 crawls at once.

## Toolkit

`SpicrawlToolkit` gives an agent the whole API. Tool names and arguments match the Spicrawl MCP server.

```python
from langchain_spicrawl import SpicrawlToolkit

tools = SpicrawlToolkit().get_tools()
```

| Area | Tools (`spicrawl_` prefix) |
|---|---|
| Pages and sites | `scrape`, `map`, `crawl_start`, `crawl_status`, `crawl_pages`, `crawls_list`, `brand`, `jobs_search` |
| Batch | `batch_submit`, `batch_list`, `batch_status`, `batch_results`, `batch_task_content`, `batch_retry`, `batch_add_items`, `batch_close` |
| Sessions | `session_create`, `session_list`, `session_get` |
| Cloud browser | `browser_connect_url`, `browser_live_view`, `browser_control` |
| Usage and request log | `usage`, `usage_summary`, `usage_reconciliation`, `requests_list`, `request_get` |
| Webhooks (`webhooks` scope) | `webhooks_list`, `webhook_get`, `webhook_update`, `webhook_test`, `webhook_deliveries` |
| Monitors (`monitors` scope) | `monitors_list`, `monitor_get`, `monitor_create`, `monitor_update`, `monitor_check`, `monitor_changes`, `monitor_pages`, `monitors_latest_changes`, `monitor_review` |

Left out unless you ask:

- `include_destructive=True`: `crawl_cancel`, `batch_cancel`, `session_release`, `session_delete`,
  `webhook_delete`, `monitor_delete`.
- `include_secrets=True`: `webhook_create` (returns the signing secret) and `session_context` (returns
  login cookies).
- Both: `webhook_rotate_secret`.

The browser tools are in the default set; their URLs carry a single-use token, never your API key.
`SpicrawlCrawlTool` (`spicrawl_crawl`, one blocking call) is not in the toolkit; add it yourself if you
prefer it to start, status and pages.

## Cost, retries and errors

- With no engine options a scrape runs `mode=auto`: a fetch costs 1 credit, JavaScript rendering 1
  and a full browser 2, and only the step that returned the page is billed. `js_render: true` forces
  JavaScript rendering and costs 1; `js_render: false` forces a plain fetch. Failures cost 0. A cached result is billed at
  the price of the fetch that stored it. See [Credits](https://docs.spicrawl.com/credits).
- Only errors the API marks `retryable` are retried, after `Retry-After`. A dropped connection is never
  retried, because the scrape may already have run and been billed. Reading a crawl's status and pages
  is free to repeat, so those reads are retried.
- A site that answers 4xx or 5xx (an access-denied page, a 404) is raised as `SpicrawlError` with
  `code == "TARGET_STATUS"`, not returned as content.
- Every `SpicrawlError` carries `code` (for example `ERR::LIMIT::RATE_LIMITED`), `status`, `retryable`
  and `request_id`. All codes are listed in the [error reference](https://docs.spicrawl.com/errors).

```python
from langchain_spicrawl import SpicrawlError, SpicrawlLoader

try:
    SpicrawlLoader("https://example.com").load()
except SpicrawlError as err:
    print(err.code, err.status, err.request_id)
```

## Development

```bash
make test               # unit tests, HTTP mocked, sockets disabled
make lint               # ruff and mypy
make integration_test   # live; needs SPICRAWL_API_KEY, spends credits
```

## License

MIT
