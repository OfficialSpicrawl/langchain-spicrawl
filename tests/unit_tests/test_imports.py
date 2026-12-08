from langchain_spicrawl import __all__

EXPECTED = [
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


def test_all_imports() -> None:
    assert sorted(EXPECTED) == sorted(__all__)
