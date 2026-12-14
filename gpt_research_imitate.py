"""
Jungheinrich global physical-location research agent.

Uses:
  - OpenAI Responses API
  - GPT-6.3 Astra (configurable)
  - OpenAI hosted web_search tool

Outputs:
  - output/locations.json
  - output/locations.csv

Install:
    python -m pip install --upgrade openai pandas python-dotenv

Configure a .env file:
    OPENAI_API_KEY=your_api_key
    OPENAI_MODEL=gpt-6.3-astra

Run:
    python jungheinrich_location_research.py

Notes:
  * This is an evidence-led research tool, not a guarantee that every
    location worldwide will be found.
  * It distinguishes confirmed locations from candidates that need review.
  * It does not treat a country-level sales presence as proof of a specific
    physical branch address.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

load_dotenv()

API_KEY = os.getenv("OPENAI_API_KEY")
MODEL = os.getenv("OPENAI_MODEL", "gpt-6.3-astra")
COMPANY = os.getenv("COMPANY_NAME", "Jungheinrich")
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "output"))

# Higher reasoning and a larger search context are useful for multi-source
# company research. Adjust these if cost or latency is a concern.
REASONING_EFFORT = os.getenv("OPENAI_REASONING_EFFORT", "high")
SEARCH_CONTEXT_SIZE = os.getenv("SEARCH_CONTEXT_SIZE", "high")
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "14000"))

# Number of research passes. The script uses three distinct passes:
# discovery, expansion, then verification/consolidation.
PAUSE_BETWEEN_CALLS_SECONDS = 2

if not API_KEY:
    raise RuntimeError(
        "OPENAI_API_KEY was not found. Add it to your .env file or "
        "set it as an environment variable."
    )

client = OpenAI(api_key=API_KEY)


# ---------------------------------------------------------------------------
# Expected data structure
# ---------------------------------------------------------------------------

JSON_INSTRUCTIONS = """
Return ONLY valid JSON. Do not wrap it in Markdown code fences.

Use this exact top-level structure:
{
  "company": "company name",
  "research_scope": "short description",
  "locations": [
    {
      "location_name": "recognised site or branch name, if available",
      "street_address": "street and building address, or null",
      "city": "city or locality, or null",
      "region": "state, province or region, or null",
      "postal_code": "postal code, or null",
      "country": "country",
      "location_type": "headquarters | office | sales_branch | service_centre | manufacturing_plant | warehouse | distribution_centre | research_and_development | refurbishment_centre | training_centre | subsidiary_office | other",
      "activities": ["specific activities supported by evidence"],
      "operating_entity": "legal entity operating the site, or null",
      "operational_relationship": "owned | subsidiary | directly_operated | partner_operated | unclear",
      "verification_status": "confirmed | candidate | needs_review",
      "confidence": 0,
      "evidence_summary": "brief explanation of what the sources establish",
      "sources": [
        {
          "title": "source page/document title",
          "url": "full source URL",
          "source_type": "official_company | annual_report | government | reputable_third_party | other"
        }
      ]
    }
  ],
  "countries_with_presence": [],
  "limitations": [],
  "research_notes": []
}

Rules:
- confidence must be an integer from 0 to 100.
- Do not invent street addresses, branch names, activities, or subsidiaries.
- A country sales organisation is not itself a physical location unless a
  specific physical site can be identified.
- Include a location only when a source supports a physical site or a
  specifically identified operating facility.
- If only a city is supported, leave street_address null and explain why.
- Prefer official Jungheinrich pages, official country websites, annual
  reports, subsidiary registers and government/company registry sources.
- Use independent reputable sources to corroborate official sources where
  possible.
- Keep source URLs specific to the page that supports the location.
- Distinguish a Jungheinrich-operated site from an independent distributor,
  dealer, partner or customer site.
- Do not list customer warehouses merely because Jungheinrich equipment is
  installed there.
- Do not claim the result is exhaustive unless the evidence supports that.
- Deduplicate locations that appear under spelling variations or multiple
  source pages. Do not merge different facilities just because they share a
  city.
- Use null for unknown fields. Never fill missing information by guessing.
"""


def call_research_agent(stage_name: str, prompt: str) -> str:
    """Call the current configured GPT model with mandatory web research."""
    print(f"\n{'=' * 78}")
    print(f"RESEARCH STAGE: {stage_name}")
    print(f"MODEL: {MODEL}")
    print(f"{'=' * 78}")

    response = client.responses.create(
        model=MODEL,
        reasoning={"effort": REASONING_EFFORT},
        tools=[
            {
                "type": "web_search",
                "search_context_size": SEARCH_CONTEXT_SIZE,
            }
        ],
        # Require the model to use web search during each research pass.
        tool_choice="required",
        input=prompt,
        max_output_tokens=MAX_OUTPUT_TOKENS,
    )

    result = response.output_text or ""
    if not result.strip():
        raise RuntimeError(
            f"The model returned no text during stage: {stage_name}"
        )

    print(f"Stage completed. Output characters: {len(result):,}")
    return result


def parse_json_response(raw_text: str) -> dict[str, Any]:
    """Parse JSON, tolerating accidental Markdown fences or surrounding text."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("The model did not return a valid JSON object.")
        data = json.loads(cleaned[start : end + 1])

    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object from the research model.")

    data.setdefault("locations", [])
    if not isinstance(data["locations"], list):
        raise ValueError("'locations' must be a JSON array.")

    return data


def location_identity(location: dict[str, Any]) -> str:
    """Create a conservative identity key for duplicate detection."""
    fields = [
        location.get("street_address"),
        location.get("city"),
        location.get("region"),
        location.get("postal_code"),
        location.get("country"),
        location.get("operating_entity"),
    ]
    normalised = [
        re.sub(r"\s+", " ", str(value or "").strip().lower())
        for value in fields
    ]
    return "|".join(normalised)


def merge_sources(locations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge exact-address duplicates while preserving all source evidence."""
    merged: dict[str, dict[str, Any]] = {}

    for item in locations:
        if not isinstance(item, dict):
            continue

        key = location_identity(item)

        # If there is no address and no city, don't merge unrelated unknowns.
        if not item.get("street_address") and not item.get("city"):
            key = f"{key}|{item.get('location_name', '')}|{len(merged)}"

        if key not in merged:
            item["sources"] = item.get("sources") or []
            item["activities"] = item.get("activities") or []
            merged[key] = item
            continue

        existing = merged[key]

        for field in ("activities",):
            values = list(existing.get(field) or [])
            for value in item.get(field) or []:
                if value not in values:
                    values.append(value)
            existing[field] = values

        source_list = existing.get("sources") or []
        known_urls = {
            source.get("url")
            for source in source_list
            if isinstance(source, dict)
        }
        for source in item.get("sources") or []:
            if isinstance(source, dict) and source.get("url") not in known_urls:
                source_list.append(source)
                known_urls.add(source.get("url"))
        existing["sources"] = source_list

        # Keep the more complete value for ordinary scalar fields.
        for field, value in item.items():
            if field in {"sources", "activities"}:
                continue
            if (existing.get(field) is None or existing.get(field) == "") and value:
                existing[field] = value

        # A confirmed record should not be downgraded by a duplicate candidate.
        status_rank = {"needs_review": 0, "candidate": 1, "confirmed": 2}
        old_status = existing.get("verification_status", "needs_review")
        new_status = item.get("verification_status", "needs_review")
        if status_rank.get(new_status, 0) > status_rank.get(old_status, 0):
            existing["verification_status"] = new_status

        existing["confidence"] = max(
            int(existing.get("confidence") or 0),
            int(item.get("confidence") or 0),
        )

    return list(merged.values())


def write_outputs(data: dict[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    locations = data.get("locations", [])
    data["locations"] = merge_sources(locations)
    data["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    data["model"] = MODEL

    json_path = OUTPUT_DIR / "locations.json"
    csv_path = OUTPUT_DIR / "locations.csv"

    json_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    rows = []
    for location in data["locations"]:
        source_items = location.get("sources") or []
        rows.append(
            {
                "location_name": location.get("location_name"),
                "street_address": location.get("street_address"),
                "city": location.get("city"),
                "region": location.get("region"),
                "postal_code": location.get("postal_code"),
                "country": location.get("country"),
                "location_type": location.get("location_type"),
                "activities": "; ".join(location.get("activities") or []),
                "operating_entity": location.get("operating_entity"),
                "operational_relationship": location.get(
                    "operational_relationship"
                ),
                "verification_status": location.get("verification_status"),
                "confidence": location.get("confidence"),
                "evidence_summary": location.get("evidence_summary"),
                "source_urls": " | ".join(
                    source.get("url", "")
                    for source in source_items
                    if isinstance(source, dict)
                ),
            }
        )

    columns = [
        "location_name", "street_address", "city", "region", "postal_code",
        "country", "location_type", "activities", "operating_entity",
        "operational_relationship", "verification_status", "confidence",
        "evidence_summary", "source_urls",
    ]
    pd.DataFrame(rows, columns=columns).to_csv(
        csv_path, index=False, encoding="utf-8-sig"
    )

    print("\nResearch files created:")
    print(f"  JSON: {json_path.resolve()}")
    print(f"  CSV:  {csv_path.resolve()}")


# ---------------------------------------------------------------------------
# Research workflow
# ---------------------------------------------------------------------------

def research_company(company_name: str) -> dict[str, Any]:
    # PASS 1: Discover the company's global footprint and likely site list.
    discovery_prompt = f"""
You are an investigative corporate research analyst. Research the company
"{company_name}" and discover its physical operating footprint worldwide.

Search the live web. Start with the company's official global website,
country selector, contact pages, location finder, annual reports, subsidiary
registers, manufacturing pages, careers/site pages and official local
subsidiary websites.

Search broadly for:
- global headquarters and regional headquarters;
- country offices and sales branches;
- service and repair centres;
- manufacturing and assembly plants;
- warehouses, spare-parts hubs and distribution centres;
- research, engineering and software development sites;
- training centres and refurbishment facilities;
- named subsidiaries with identifiable physical premises.

Follow relevant links and investigate country-specific pages. Do not stop at
a country list. Seek actual city and street-level locations.

Return as many evidence-supported physical sites as you can find. Include
source URLs for every location. Clearly mark candidates where the address or
operating relationship is not yet established.

{JSON_INSTRUCTIONS}
"""

    discovery_raw = call_research_agent("1 - Global discovery", discovery_prompt)
    discovery = parse_json_response(discovery_raw)

    time.sleep(PAUSE_BETWEEN_CALLS_SECONDS)

    # PASS 2: Expand the footprint and search for omissions.
    expansion_prompt = f"""
Continue the research for "{company_name}". This is an expansion pass, not
a summary of the first pass.

Use web search to find physical locations missing from the candidate list.
Investigate countries and regions where the company has direct sales
companies, subsidiaries, manufacturing operations or service networks.
Search local-language pages when useful.

Specifically:
1. Find official country contact/location pages and branch finders.
2. Search for city-level branch addresses and service-centre addresses.
3. Search annual reports and subsidiary lists for operating entities and sites.
4. Find manufacturing, logistics, spare-parts and refurbishment facilities.
5. Check whether apparent sites are actually operated by the company,
   subsidiaries, partners, dealers or customers.
6. Add only new or materially improved location records.
7. Do not repeat records already present unless you add stronger evidence,
   a full address or a missing operating activity.

FIRST-PASS FINDINGS:
{json.dumps(discovery, ensure_ascii=False)[:50000]}

{JSON_INSTRUCTIONS}
"""

    expansion_raw = call_research_agent("2 - Global expansion", expansion_prompt)
    expansion = parse_json_response(expansion_raw)

    time.sleep(PAUSE_BETWEEN_CALLS_SECONDS)

    # PASS 3: Verify, classify, deduplicate and produce the final register.
    verification_prompt = f"""
You are the final verification analyst for a global corporate location
research project on "{company_name}".

Review the discovery and expansion results below. Use web search to verify
the records against the underlying source pages. Prioritise official company
sources and specific location pages.

For each candidate:
- Confirm that it is a real physical site.
- Confirm its address as far as the sources allow.
- Confirm the country and city.
- Determine the relationship to the company: owned, subsidiary,
  directly_operated, partner_operated or unclear.
- Classify the site using the supplied location_type categories.
- Remove customer sites, generic country presences and unsupported guesses.
- Merge duplicate references to the same physical address.
- Keep separate facilities in the same city separate when their addresses
  or functions differ.
- Mark records as confirmed only when credible evidence supports the
  physical site. Otherwise use candidate or needs_review.
- Give each record a confidence score and a short evidence explanation.
- Keep all useful supporting source URLs.

DISCOVERY RESULTS:
{json.dumps(discovery, ensure_ascii=False)[:45000]}

EXPANSION RESULTS:
{json.dumps(expansion, ensure_ascii=False)[:45000]}

Return the final consolidated location register. Also report countries where
the company has a presence, but do not turn country-level presence into a
made-up physical address. State research limitations and any areas requiring
manual follow-up.

{JSON_INSTRUCTIONS}
"""

    final_raw = call_research_agent("3 - Verification and consolidation", verification_prompt)
    final_data = parse_json_response(final_raw)

    final_data["company"] = final_data.get("company") or company_name
    final_data["research_method"] = (
        "Three-pass GPT web research: discovery, expansion, verification "
        "and consolidation."
    )
    final_data["research_pass_counts"] = {
        "discovery_locations": len(discovery.get("locations", [])),
        "expansion_locations": len(expansion.get("locations", [])),
        "final_locations_before_deduplication": len(
            final_data.get("locations", [])
        ),
    }

    return final_data


def print_summary(data: dict[str, Any]) -> None:
    locations = data.get("locations", [])
    confirmed = sum(
        1 for item in locations
        if item.get("verification_status") == "confirmed"
    )
    candidates = sum(
        1 for item in locations
        if item.get("verification_status") == "candidate"
    )
    needs_review = sum(
        1 for item in locations
        if item.get("verification_status") == "needs_review"
    )

    countries = sorted(
        {
            str(item.get("country")).strip()
            for item in locations
            if item.get("country")
        }
    )

    print("\n" + "=" * 78)
    print(f"RESEARCH SUMMARY: {data.get('company', COMPANY)}")
    print("=" * 78)
    print(f"Physical locations found: {len(locations)}")
    print(f"Confirmed:                {confirmed}")
    print(f"Candidates:                {candidates}")
    print(f"Needs review:              {needs_review}")
    print(f"Countries represented:     {len(countries)}")
    print("\nCountries:")
    for country in countries:
        print(f"  - {country}")

    limitations = data.get("limitations") or []
    if limitations:
        print("\nResearch limitations:")
        for limitation in limitations:
            print(f"  - {limitation}")


def main() -> None:
    company_name = " ".join(sys.argv[1:]).strip() or COMPANY

    print(f"Starting global physical-location research for: {company_name}")
    print(f"Configured model: {MODEL}")
    print("This process makes three web-research API calls and may take a while.")

    try:
        result = research_company(company_name)
        write_outputs(result)
        print_summary(result)
    except KeyboardInterrupt:
        print("\nResearch interrupted by user.")
        raise SystemExit(130)
    except Exception as exc:
        print(f"\nResearch failed: {exc}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
