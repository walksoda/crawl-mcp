"""LLM extraction tools: what is sent to the model, and how cuts are reported."""

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from crawl4ai_mcp.core import crawler_core
from crawl4ai_mcp.core.extraction_entity import extract_entities
from crawl4ai_mcp.core.extraction_intelligent import intelligent_extract
from crawl4ai_mcp.core.extraction_structured import extract_structured_data
from crawl4ai_mcp.models import CrawlResponse, StructuredExtractionRequest
from crawl4ai_mcp.server_tools.extraction_tools import register_extraction_tools
from crawl4ai_mcp.utils.llm_extraction import LLMExtractionClient
from crawl4ai_mcp.utils.llm_page_text import (
    MAX_CHARS_ENV,
    MAX_TOKENS_ENV,
    llm_max_tokens,
    llm_page_text,
)

URL = "https://example.com/page"
REPLY = json.dumps({
    "structured_data": {"name": "Acme"},
    "extracted_data": "Acme",
    "entities": {"organizations": [{"value": "Acme"}]},
})


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(MAX_CHARS_ENV, raising=False)
    monkeypatch.delenv(MAX_TOKENS_ENV, raising=False)


@pytest.fixture
def llm(monkeypatch):
    """Fake LLM client; records from_config and call_llm arguments."""
    client = MagicMock(provider="openai", model="m")
    client.call_llm = AsyncMock(return_value=REPLY)
    client.parse_json_response = LLMExtractionClient.parse_json_response
    client.from_config = MagicMock(return_value=client)
    monkeypatch.setattr(LLMExtractionClient, "from_config", client.from_config)
    return client


@pytest.fixture
def page(monkeypatch):
    def _set(content, markdown):
        monkeypatch.setattr(crawler_core, "_internal_crawl_url", AsyncMock(
            return_value=CrawlResponse(success=True, url=URL, content=content, markdown=markdown)
        ))
    return _set


async def _structured():
    result = await extract_structured_data(StructuredExtractionRequest(
        url=URL, extraction_type="llm", extraction_schema={"name": "Company name"},
    ))
    return result.extracted_data


async def _intelligent():
    return await intelligent_extract(URL, "company name")


async def _entities():
    return await extract_entities(URL, ["organizations"], use_llm=True)


# (tool, default character limit, how to read the warning)
TOOLS = [
    pytest.param(_structured, 40000, lambda r: r.get("warning"), id="structured"),
    pytest.param(_intelligent, 50000, lambda r: (r.get("warnings") or [None])[0], id="intelligent"),
    pytest.param(_entities, 40000, lambda r: (r.get("warnings") or [None])[0], id="entities"),
]


def _prompt(llm):
    return llm.call_llm.await_args.kwargs["prompt"]


class TestLimits:
    @pytest.mark.parametrize("raw", ["", "abc", "0", "-5", "1.5"])
    def test_invalid_values_use_the_default(self, monkeypatch, raw):
        monkeypatch.setenv(MAX_CHARS_ENV, raw)
        monkeypatch.setenv(MAX_TOKENS_ENV, raw)
        assert len(llm_page_text(None, "m" * 50, 10)[0]) == 10
        assert llm_max_tokens() == 4000

    def test_text_at_the_limit_is_not_cut(self):
        assert llm_page_text(None, "m" * 10, 10) == ("m" * 10, None)

    def test_warning_names_the_sizes_and_source(self):
        assert "first 10 of 1,234 characters of the page HTML" in llm_page_text("h" * 1234, None, 10)[1]

    def test_no_content(self):
        assert llm_page_text(None, None, 10) == ("", None)


@pytest.mark.parametrize("run, default, warning", TOOLS)
class TestTools:
    @pytest.mark.asyncio
    async def test_sends_markdown_not_html(self, llm, page, run, default, warning):
        page("<nav>HTML-ONLY</nav>", "ARTICLE-BODY")
        result = await run()
        assert "ARTICLE-BODY" in _prompt(llm)
        assert "HTML-ONLY" not in _prompt(llm)
        assert warning(result) is None

    @pytest.mark.asyncio
    async def test_falls_back_to_html(self, llm, page, run, default, warning):
        page("<p>HTML-BODY</p>", " \n")
        await run()
        assert "HTML-BODY" in _prompt(llm)

    @pytest.mark.asyncio
    async def test_cuts_at_the_default_and_warns(self, llm, page, run, default, warning):
        page("<p></p>", "\u00a4" * (default + 1))
        result = await run()
        assert _prompt(llm).count("\u00a4") == default
        assert f"first {default:,} of {default + 1:,}" in warning(result)
        assert llm.call_llm.await_args.kwargs["max_tokens"] == 4000

    @pytest.mark.asyncio
    async def test_env_limits_apply(self, llm, page, monkeypatch, run, default, warning):
        monkeypatch.setenv(MAX_CHARS_ENV, "60000")
        monkeypatch.setenv(MAX_TOKENS_ENV, "9000")
        page("<p></p>", "\u00a4" * 60000)
        result = await run()
        assert _prompt(llm).count("\u00a4") == 60000
        assert warning(result) is None
        assert llm.call_llm.await_args.kwargs["max_tokens"] == 9000

    @pytest.mark.asyncio
    async def test_warns_when_the_reply_is_not_json(self, llm, page, run, default, warning):
        llm.call_llm.return_value = '{"cut off'
        page("<p></p>", "m" * (default + 1))
        assert "results may be incomplete" in warning(await run())


class TestStructuredToolRouting:
    """extract_structured_data(extraction_type="llm") at the MCP tool layer."""

    def _tool(self):
        from crawl4ai_mcp.tools import web_crawling
        tools = {}

        class FakeMcp:
            def tool(self, *args, **kwargs):
                return lambda fn: tools.setdefault(fn.__name__, fn)

        register_extraction_tools(FakeMcp(), lambda: (web_crawling, None, None, None, None))
        return tools["extract_structured_data"]

    @pytest.mark.asyncio
    async def test_reaches_the_llm_with_the_configured_defaults(self, llm, page):
        page("<p></p>", "Acme")
        result = await self._tool()(
            url=URL, extraction_type="llm", extraction_schema={"name": "Company name"}
        )
        assert result["extracted_data"]["structured_data"] == {"name": "Acme"}
        assert result["processing_method"] == "llm_structured_extraction"
        llm.from_config.assert_called_once_with(None, None)

    @pytest.mark.asyncio
    async def test_warning_survives_the_response_token_limit(self, llm, page):
        page("<p>word</p> " * 40000, "word " * 40000)
        result = await self._tool()(
            url=URL, extraction_type="llm", extraction_schema={"name": "Company name"}
        )
        assert result["token_limit_applied"] is True
        assert "sent to the LLM" in result["extracted_data"]["warning"]

    @pytest.mark.asyncio
    async def test_requires_a_schema(self, llm, page):
        page("<p></p>", "Acme")
        result = await self._tool()(url=URL, extraction_type="llm")
        assert result["success"] is False
        assert "extraction_schema" in result["error"]
        llm.call_llm.assert_not_awaited()
