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
