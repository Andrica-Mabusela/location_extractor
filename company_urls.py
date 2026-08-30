"""
Company Website URL Retrieval Pipeline
========================================

Given (company_name, business_type), retrieves the most likely official
website URL using a search-and-verify approach rather than a trained model:

  1. search_candidates()  -> query Google Custom Search for candidate URLs
  2. pick_best_url()      -> ask an Ld0b7f9f6731a71dc32ca26c9d696c3b1210be5a5LM (Bedrock Nova) to disambiguate,
                              using business_type as the deciding signal
  3. verify_url()         -> fetch the chosen URL, confirm it's live and
                              relevant, retry with the next candidate if not

Setup required:
  - Serper.dev API key (https://serper.dev) — sign up, no control panel/UI
    config needed, just an API key from the dashboard
  - AWS credentials configured for Bedrock (same as your location pipeline)

Install:
  pip install requests boto3 beautifulsoup4
"""

import json
import re
import time
from dataclasses import dataclass, field

import boto3
import requests
from bs4 import BeautifulSoup

# SERPER_API_KEY = ""
BEDROCK_MODEL_ID = "amazon.nova-pro-v1:0"  # or nova-lite for cheaper/faster
REQUEST_TIMEOUT = 8
MAX_CANDIDATES = 5

bedrock_client = boto3.client("bedrock-runtime", region_name="us-east-1")


@dataclass
class Candidate:
    url: str
    title: str
    snippet: str


@dataclass
class RetrievalResult:
    company_name: str
    business_type: str
    url: str | None
    confidence: str  # "verified" | "unverified" | "not_found"
    candidates_tried: list[str] = field(default_factory=list)


# --- Known directory/aggregator domains we never want as the "official" site
EXCLUDED_DOMAINS = {
    "linkedin.com", "facebook.com", "instagram.com", "twitter.com", "x.com",
    "wikipedia.org", "bloomberg.com", "crunchbase.com", "yelp.com",
    "yellowpages.com", "indeed.com", "glassdoor.com", "youtube.com",
}


def _domain_of(url: str) -> str:
    return re.sub(r"^https?://(www\.)?", "", url).split("/")[0].lower()


def search_candidates(company_name: str, business_type: str) -> list[Candidate]:
    """Query Serper.dev (Google SERP results) and return filtered, deduplicated candidates."""
    query = f'"{company_name}" {business_type} official website'
    resp = requests.post(
        "https://google.serper.dev/search",
        headers={
            "X-API-KEY": SERPER_API_KEY,
            "Content-Type": "application/json",
        },
        json={"q": query, "num": 10},
        timeout=REQUEST_TIMEOUT,
    )
    resp.raise_for_status()
    items = resp.json().get("organic", [])

    seen_domains = set()
    candidates = []
    for item in items:
        url = item.get("link", "")
        domain = _domain_of(url)
        if not url or domain in EXCLUDED_DOMAINS or domain in seen_domains:
            continue
        seen_domains.add(domain)
        candidates.append(Candidate(
            url=url,
            title=item.get("title", ""),
            snippet=item.get("snippet", ""),
        ))
        if len(candidates) >= MAX_CANDIDATES:
            break
    return candidates


def _build_disambiguation_prompt(company_name: str, business_type: str,
                                  candidates: list[Candidate]) -> str:
    listed = "\n".join(
        f"{i+1}. URL: {c.url}\n   Title: {c.title}\n   Snippet: {c.snippet}"
        for i, c in enumerate(candidates)
    )
    return f"""You are matching a company to its official website.

Company name: {company_name}
Business type / operations: {business_type}

Candidate search results:
{listed}

Pick the single candidate that is most likely the company's own official
website (not a directory, review site, or unrelated company with a similar
name). Use the business type to break ties when multiple companies share
a name.

Respond with ONLY a JSON object, no other text:
{{"choice_index": <1-based index or 0 if none match>, "reason": "<one short sentence>"}}
"""


def pick_best_url(company_name: str, business_type: str,
                   candidates: list[Candidate]) -> tuple[Candidate | None, str]:
    """Ask Bedrock Nova to disambiguate among candidates."""
    if not candidates:
        return None, "no candidates found"

    prompt = _build_disambiguation_prompt(company_name, business_type, candidates)
    response = bedrock_client.converse(
        modelId=BEDROCK_MODEL_ID,
        messages=[{"role": "user", "content": [{"text": prompt}]}],
        inferenceConfig={"temperature": 0, "maxTokens": 200},
    )
    raw_text = response["output"]["message"]["content"][0]["text"]
    match = re.search(r"\{.*\}", raw_text, re.DOTALL)
    if not match:
        return None, "could not parse LLM response"

    parsed = json.loads(match.group(0))
    idx = parsed.get("choice_index", 0)
    reason = parsed.get("reason", "")
    if idx == 0 or idx > len(candidates):
        return None, reason
    return candidates[idx - 1], reason


def verify_url(url: str, business_type: str) -> bool:
    """Fetch the URL and do a light relevance/liveness check."""
    try:
        resp = requests.get(url, timeout=REQUEST_TIMEOUT,
                             headers={"User-Agent": "Mozilla/5.0"})
        if resp.status_code >= 400:
            return False
        soup = BeautifulSoup(resp.text, "html.parser")
        page_text = (soup.title.get_text() if soup.title else "") + " " + \
                    " ".join(m.get("content", "") for m in soup.find_all("meta"))
        # crude relevance check: at least one keyword from business_type present
        keywords = [w.lower() for w in re.findall(r"\w+", business_type) if len(w) > 3]
        return any(kw in page_text.lower() for kw in keywords) if keywords else True
    except requests.RequestException:
        return False


def retrieve_company_url(company_name: str, business_type: str) -> RetrievalResult:
    """Full pipeline: search -> disambiguate -> verify, with fallback to next candidate."""
    candidates = search_candidates(company_name, business_type)
    tried = []

    remaining = candidates[:]
    while remaining:
        chosen, reason = pick_best_url(company_name, business_type, remaining)
        if chosen is None:
            break
        tried.append(chosen.url)
        if verify_url(chosen.url, business_type):
            return RetrievalResult(company_name, business_type, chosen.url,
                                    "verified", tried)
        remaining = [c for c in remaining if c.url != chosen.url]
        time.sleep(0.3)  # be polite between requests

    # nothing verified — fall back to the top unverified candidate if any were found
    if tried:
        return RetrievalResult(company_name, business_type, tried[0],
                                "unverified", tried)
    return RetrievalResult(company_name, business_type, None, "not_found", tried)


if __name__ == "__main__":
    result = retrieve_company_url(
        company_name="ballito motor holdings (pty) ltd",
        business_type="wholesale and retail trade, repair of specified items, hotels and restaurants",
    )
    print(result)
