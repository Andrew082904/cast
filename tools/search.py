"""
Web search tool — uses DuckDuckGo, no API key required.
Returns a list of {title, url, snippet} results.
"""

from duckduckgo_search import DDGS


def web_search(query: str, max_results: int = 5) -> list[dict]:
    """Search the web and return results."""
    with DDGS() as ddgs:
        results = list(ddgs.text(query, max_results=max_results))
    return [
        {
            "title": r.get("title", ""),
            "url": r.get("href", ""),
            "snippet": r.get("body", ""),
        }
        for r in results
    ]


def fetch_page(url: str, max_chars: int = 4000) -> dict:
    """Fetch a URL and return its text content."""
    import urllib.request, html
    from html.parser import HTMLParser

    class TextExtractor(HTMLParser):
        def __init__(self):
            super().__init__()
            self.text = []
            self._skip = False

        def handle_starttag(self, tag, attrs):
            if tag in ("script", "style", "nav", "footer"):
                self._skip = True

        def handle_endtag(self, tag):
            if tag in ("script", "style", "nav", "footer"):
                self._skip = False

        def handle_data(self, data):
            if not self._skip:
                stripped = data.strip()
                if stripped:
                    self.text.append(stripped)

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = resp.read().decode("utf-8", errors="ignore")
        parser = TextExtractor()
        parser.feed(raw)
        text = " ".join(parser.text)
        text = html.unescape(text)[:max_chars]
        return {"url": url, "content": text}
    except Exception as e:
        return {"url": url, "error": str(e)}
