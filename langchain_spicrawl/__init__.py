"""LangChain integration for Spicrawl, the web scraping API."""

from langchain_spicrawl._client import VERSION as __version__
from langchain_spicrawl._client import SpicrawlError
from langchain_spicrawl.document_loaders import (
    SpicrawlCrawlLoader,
    SpicrawlJobsLoader,
    SpicrawlLoader,
)
from langchain_spicrawl.toolkit import SpicrawlAPITool, SpicrawlToolkit
from langchain_spicrawl.tools import (
    SpicrawlBrandInput,
    SpicrawlBrandTool,
    SpicrawlCrawlInput,
    SpicrawlCrawlTool,
    SpicrawlJobSearchInput,
    SpicrawlJobSearchTool,
    SpicrawlMapInput,
    SpicrawlMapTool,
    SpicrawlScrapeInput,
    SpicrawlScrapeTool,
)

__all__ = [
    "SpicrawlAPITool",
    "SpicrawlBrandInput",
    "SpicrawlBrandTool",
    "SpicrawlCrawlInput",
    "SpicrawlCrawlLoader",
    "SpicrawlCrawlTool",
    "SpicrawlError",
    "SpicrawlJobSearchInput",
    "SpicrawlJobSearchTool",
    "SpicrawlJobsLoader",
    "SpicrawlLoader",
    "SpicrawlMapInput",
    "SpicrawlMapTool",
    "SpicrawlScrapeInput",
    "SpicrawlScrapeTool",
    "SpicrawlToolkit",
    "__version__",
]
