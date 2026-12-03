"""LangChain integration for Spicrawl, the web scraping API."""

from langchain_spicrawl._client import VERSION as __version__
from langchain_spicrawl._client import SpicrawlError
from langchain_spicrawl.document_loaders import SpicrawlJobsLoader, SpicrawlLoader
from langchain_spicrawl.tools import (
    SpicrawlBrandInput,
    SpicrawlBrandTool,
    SpicrawlJobSearchInput,
    SpicrawlJobSearchTool,
    SpicrawlScrapeInput,
    SpicrawlScrapeTool,
)

__all__ = [
    "SpicrawlBrandInput",
    "SpicrawlBrandTool",
    "SpicrawlError",
    "SpicrawlJobSearchInput",
    "SpicrawlJobSearchTool",
    "SpicrawlJobsLoader",
    "SpicrawlLoader",
    "SpicrawlScrapeInput",
    "SpicrawlScrapeTool",
    "__version__",
]
