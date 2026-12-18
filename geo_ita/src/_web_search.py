"""Optional search provider. No credentials or requests unless explicitly configured."""
import logging
import os
from urllib.parse import urlparse

import requests

log = logging.getLogger(__name__)


def web_search_enabled():
    return bool(os.environ.get("GEO_ITA_BRAVE_API_KEY", "").strip())


def search_urls(query, limit=1):
    """Return Brave Search result URLs, or [] when disabled/unavailable."""
    key = os.environ.get("GEO_ITA_BRAVE_API_KEY", "").strip()
    if not key or limit <= 0:
        return []
    try:
        response = requests.get(
            "https://api.search.brave.com/res/v1/web/search",
            headers={"Accept": "application/json", "X-Subscription-Token": key},
            params={"q": query, "count": min(int(limit), 20), "country": "IT",
                    "search_lang": "it"},
            timeout=15,
        )
        response.raise_for_status()
        results = response.json().get("web", {}).get("results", [])
        urls = []
        for result in results:
            url = result.get("url", "")
            parsed = urlparse(url)
            if parsed.scheme in {"http", "https"} and parsed.hostname and url not in urls:
                urls.append(url)
        return urls[:limit]
    except (requests.RequestException, ValueError, TypeError, AttributeError):
        # Do not log request headers, keys or the user's search terms.
        log.warning("Optional web search unavailable; leaving unmatched values unresolved.")
        return []
