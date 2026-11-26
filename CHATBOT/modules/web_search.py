"""Tavily Web Search integration for grounded, up-to-date answers."""

from __future__ import annotations

import re
from typing import Any

from tavily import TavilyClient

from config import TAVILY_API_KEY, WEB_SEARCH_MAX_RESULTS
from utils.helpers import sanitize_error_message


class WebSearchError(Exception):
    """User-friendly error raised when Tavily web search fails."""


_AUTO_SEARCH_PATTERN = re.compile(
    r"\b("
    r"latest|newest|recent|recently|today|yesterday|current|currently|"
    r"news|headline|update|updates|release|released|version|"
    r"price|stock|weather|forecast|score|standings|election|"
    r"2024|2025|2026|2027|who is the current|what happened"
    r")\b",
    re.IGNORECASE,
)


def is_tavily_configured(api_key: str | None = None) -> bool:
    """Return True when a non-empty Tavily API key is available."""
    key = (api_key if api_key is not None else TAVILY_API_KEY).strip()
    return bool(key)


def should_auto_search(query: str) -> bool:
    """Return True if a prompt appears to ask for live, recent, or current facts."""
    return bool(_AUTO_SEARCH_PATTERN.search(query or ""))


def search_web(
    query: str,
    max_results: int = WEB_SEARCH_MAX_RESULTS,
    api_key: str | None = None,
) -> tuple[list[dict[str, str]], str]:
    """Query Tavily Search API and return structured sources plus prompt context."""
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        return [], ""

    key = (api_key if api_key is not None else TAVILY_API_KEY).strip()
    if not key:
        raise WebSearchError(
            "Tavily API key is not configured. Add `TAVILY_API_KEY` to `.env` to enable web search."
        )

    try:
        client = TavilyClient(api_key=key)
        response: dict[str, Any] = client.search(
            query=cleaned_query,
            search_depth="basic",
            max_results=max_results,
            include_answer=False,
        )
    except Exception as exc:
        msg = sanitize_error_message(exc)
        lower = msg.lower()
        if "unauthorized" in lower or "invalid" in lower or "401" in lower:
            raise WebSearchError(
                "Tavily authentication failed: check your `TAVILY_API_KEY`."
            ) from exc
        if "rate" in lower or "limit" in lower or "429" in lower:
            raise WebSearchError(
                "Tavily rate limit reached. Please try again shortly."
            ) from exc
        raise WebSearchError(f"Web search failed: {msg}") from exc

    raw_results = response.get("results") or []
    sources: list[dict[str, str]] = []
    context_lines: list[str] = []

    for idx, item in enumerate(raw_results, start=1):
        url = (item.get("url") or "").strip()
        if not url:
            continue
        title = (item.get("title") or url).strip()
        snippet = " ".join((item.get("content") or "").split())
        if len(snippet) > 450:
            snippet = snippet[:447].rstrip() + "..."
        sources.append({"title": title, "url": url, "snippet": snippet})
        context_lines.append(
            f"[{idx}] Title: {title}\nURL: {url}\nSnippet: {snippet}"
        )

    return sources, "\n\n".join(context_lines)
