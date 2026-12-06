"""Download StatsBomb and Wikipedia data, with a local cache.

Every download is saved under `data/cache/` the first time and read from disk
afterwards. That makes a rebuild fast and offline, and it means the exact
inputs used to build the dataset can be kept alongside it. Event files are
stored gzip-compressed because the raw JSON is about 3.5 MB per match.
"""

from __future__ import annotations

import gzip
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

STATSBOMB_BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
WIKIPEDIA_RAW = "https://en.wikipedia.org/w/index.php"
# A plain, honest client name. Wikipedia asks automated clients to identify
# themselves; no personal details are needed for that.
USER_AGENT = "MotmDatasetBuilder/1.0 (student machine-learning project)"

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "cache"


def _download(url: str, attempts: int = 4) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read()
        except Exception:  # network hiccup: wait a little longer each time
            if attempt == attempts:
                raise
            time.sleep(2 * attempt)
    raise RuntimeError("unreachable")


def _cached(path: Path, url: str) -> bytes:
    if path.exists():
        with gzip.open(path, "rb") as handle:
            return handle.read()
    data = _download(url)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb") as handle:
        handle.write(data)
    return data


def statsbomb_json(kind: str, name: str) -> Any:
    """kind is 'matches/43', 'lineups' or 'events'; name is the file stem."""
    path = CACHE_DIR / "statsbomb" / kind / f"{name}.json.gz"
    return json.loads(_cached(path, f"{STATSBOMB_BASE}/{kind}/{name}.json"))


def wikipedia_wikitext(title: str) -> str:
    """Raw wikitext of a page, or '' if the page does not exist."""
    safe_name = title.replace(" ", "_").replace("/", "_")
    path = CACHE_DIR / "wikipedia" / f"{safe_name}.txt.gz"
    query = urllib.parse.urlencode({"title": title, "action": "raw"})
    try:
        return _cached(path, f"{WIKIPEDIA_RAW}?{query}").decode("utf-8")
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return ""
        raise


def wikipedia_url(title: str) -> str:
    return "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"))
