from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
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


def verification_query(user_text: str) -> str | None:
    """Return a domain-aware search query when factual accuracy needs external grounding."""
    text = " ".join(user_text.casefold().split())
    if not text:
        return None

    buffy_terms = ("buffy", "buffyverse", "slayer", "scooby gang", "sunnydale", "watcher council")
    angel_terms = ("angel the series", "angel investigations", "wolfram", "dark horse angel")
    epic_terms = ("epic seven", "epic7", "e7 ")
    game_terms = {
        "Warframe": ("warframe",),
        "The First Descendant": ("the first descendant", "first descendant", "tfd"),
        "Pokémon": ("pokemon", "pokémon", "pokemon showdown"),
    }
    damage_terms = ("dps", "damage per second", "damage calculation", "damage formula", "damage build", "damage optimization", "damage optimisation", "optimize damage", "optimise damage", "maximize damage", "maximise damage")
    if any(term in text for term in damage_terms):
        for game, terms in game_terms.items():
            if any(term in text for term in terms):
                return f"{game} official damage formula, damage calculation mechanics, critical hits, modifiers, and DPS optimization: {user_text}"
        if any(term in text for term in epic_terms):
            return f"Epic Seven official damage formula, damage calculation mechanics, skill multipliers, critical hits, defence penetration, and damage modifiers: {user_text}"
        return f"Official game damage formula and DPS calculation mechanics: {user_text}"
    explicit_terms = (
        "verify", "fact check", "fact-check", "check sources", "look up", "research",
        "is it true", "is that true", "canon", "lore", "continuity", "accurate",
        "historically", "according to", "what episode", "which episode",
    )
    factual_question_starts = (
        "who is ", "who was ", "who owns ", "who created ", "who invented ",
        "what is ", "what are ", "what was ", "what were ", "what does ", "what did ",
        "what causes ", "what happened ", "what changed ", "what year ",
        "when is ", "when was ", "when did ", "where is ", "where are ", "where was ",
        "where did ", "which ", "how does ", "how do ", "how did ", "how much ",
        "how many ", "how long ", "why does ", "why do ", "why did ",
        "what's the difference ", "what's the current ", "what's the latest ",
    )
    social_or_identity_questions = (
        "who are you", "what are you", "what do you think", "what's on your mind",
        "how are you", "what's up", "what do you want",
    )
    current_fact_terms = (
        "current version", "latest version", "latest release", "release date",
        "compatibility", "compatible with", "supported by", "system requirements",
        "official announcement", "current price", "recent update", "patch notes",
        "law in ", "regulation in ",
    )

    if any(term in text for term in social_or_identity_questions):
        return None

    if any(term in text for term in buffy_terms):
        return f"Buffy the Vampire Slayer canon and Buffyverse Wiki: {user_text}"
    if any(term in text for term in angel_terms):
        return f"Angel television series canon and Angel Wiki: {user_text}"
    if any(term in text for term in epic_terms):
        return f"Epic Seven official game information and reliable game database: {user_text}"
    if any(term in text for term in explicit_terms):
        return user_text
    if text.startswith(factual_question_starts) or any(term in text for term in current_fact_terms):
        return user_text
    return None


def research_sources(query: str, limit: int = 5) -> list[ResearchSource]:
    """Search public web pages and fetch result pages concurrently with bounded timeouts."""
    query = query.strip()
    if not query:
        raise ValueError("Research query is empty.")

    results = []
    # DDGS providers occasionally raise DDGSException("No results found") rather
    # than returning an empty list. Try independent backends before giving up.
    for backend in ("auto", "bing", "brave"):
        try:
            results = list(DDGS().text(
                query,
                max_results=max(1, min(limit, 8)),
                backend=backend,
            ) or [])
        except Exception:
            results = []
        if results:
            break

    headers = {"User-Agent": "OblivionAI/0.1 (research companion)"}

    def extract_source(result: dict) -> ResearchSource | None:
        url = str(result.get("href") or result.get("url") or "").strip()
        title = str(result.get("title") or url).strip()
        if urlparse(url).scheme not in {"http", "https"}:
            return None
        excerpt = str(result.get("body") or "").strip()
        try:
            response = requests.get(url, headers=headers, timeout=(3, 6))
            response.raise_for_status()
            soup = BeautifulSoup(response.text[:1_500_000], "html.parser")
            for node in soup(["script", "style", "nav", "footer", "header", "noscript", "svg"]):
                node.decompose()
            page_text = " ".join(soup.get_text(" ", strip=True).split())
            if page_text:
                excerpt = page_text[:7000]
        except Exception:
            # Search-result excerpts remain useful when a page blocks scraping.
            pass
        return ResearchSource(title[:300], url, excerpt) if excerpt else None

    if not results:
        return []
    with ThreadPoolExecutor(max_workers=min(3, len(results))) as executor:
        return [source for source in executor.map(extract_source, results) if source]
