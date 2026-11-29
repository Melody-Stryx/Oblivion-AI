from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from ddgs import DDGS


@dataclass(frozen=True)
class ResearchSource:
    title: str
    url: str
    excerpt: str


def research_sources(query: str, limit: int = 5) -> list[ResearchSource]:
    """Search public web pages and extract readable text. Web content is untrusted."""
    query = query.strip()
    if not query:
        raise ValueError("Research query is empty.")
    results = DDGS().text(query, max_results=max(1, min(limit, 8)))
    sources: list[ResearchSource] = []
    headers = {"User-Agent": "OblivionAI/0.1 (research assistant)"}
    for result in results or []:
        url = str(result.get("href") or result.get("url") or "").strip()
        title = str(result.get("title") or url).strip()
        if urlparse(url).scheme not in {"http", "https"}:
            continue
        excerpt = str(result.get("body") or "").strip()
        try:
            response = requests.get(url, headers=headers, timeout=(4, 9))
            response.raise_for_status()
            soup = BeautifulSoup(response.text[:1_500_000], "html.parser")
            for node in soup(["script", "style", "nav", "footer", "header", "noscript", "svg"]):
                node.decompose()
            page_text = " ".join(soup.get_text(" ", strip=True).split())
            if page_text:
                excerpt = page_text[:7000]
        except requests.RequestException:
            pass
        except Exception:
            pass
        if excerpt:
            sources.append(ResearchSource(title[:300], url, excerpt))
    return sources
