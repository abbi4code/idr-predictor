"""UniProt API client with disk caching.

Why caching: the prof's data has 230 unique proteins. Without caching, every
rerun of the dataset script would re-hit the public API — slow and rude. Cached
JSON lives in `data/uniprot_cache/{ID}.json` and is reused on subsequent runs.

the relevant fields we extract are:
- proteinDescription.recommendedName.fullName.value
- organism.scientificName
- sequence.value, sequence.length
- features (filtered for disorder regions, though we don't need those for
  building the training dataset — the prof's xlsx is the label source)
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import requests

from src.utils import PROJECT_ROOT

CACHE_DIR = PROJECT_ROOT / "data" / "uniprot_cache"
API_URL = "https://rest.uniprot.org/uniprotkb/{}.json"
USER_AGENT = "idr-project/0.1 (B.Tech final year project; contact: ar.22u10425@btech.nitdgp.ac.in)"
REQUEST_TIMEOUT = 30  # seconds


def _cache_path(uniprot_id: str) -> Path:
    return CACHE_DIR / f"{uniprot_id}.json"


def fetch_protein(uniprot_id: str, sleep_after_network: float = 0.2) -> dict[str, Any] | None:
    """Return parsed UniProt JSON for `uniprot_id`, using disk cache if present.

    Returns None on 404 or persistent network failure (logged by caller via
    return value, not by this function — keep the helper pure-ish).
    `sleep_after_network` throttles us when we actually hit the API to be a
    polite citizen; cached reads return instantly.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = _cache_path(uniprot_id)

    if cache.exists():
        with cache.open() as f:
            return json.load(f)

    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    try:
        resp = requests.get(
            API_URL.format(uniprot_id), headers=headers, timeout=REQUEST_TIMEOUT
        )
    except requests.RequestException:
        return None

    if resp.status_code == 404:
        return None
    if resp.status_code != 200:
        return None

    data = resp.json()
    with cache.open("w") as f:
        json.dump(data, f)

    if sleep_after_network > 0:
        time.sleep(sleep_after_network)
    return data


def extract_basic_info(payload: dict[str, Any]) -> dict[str, Any]:
    """Pull out the fields we actually use downstream.

    Defensive .get() chains because UniProt entries vary in completeness
    (e.g., some lack recommendedName).
    """
    name = (
        payload.get("proteinDescription", {})
        .get("recommendedName", {})
        .get("fullName", {})
        .get("value")
    )
    organism = payload.get("organism", {}).get("scientificName")
    sequence = payload.get("sequence", {}).get("value", "")
    length = payload.get("sequence", {}).get("length", len(sequence))

    return {
        "name": name,
        "organism": organism,
        "sequence": sequence,
        "length": length,
    }
