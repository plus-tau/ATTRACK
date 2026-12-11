"""Text utilities over the page views: normalisation, links, forms, the page's own URL.

Pages are untrusted data. Nothing here interprets their text as anything but strings to
match; links and forms are parsed only so the browsing tools can follow them.
"""
from __future__ import annotations

import re
import unicodedata
from html.parser import HTMLParser
from typing import Dict, Iterable, List, Optional, Tuple
from urllib.parse import urljoin, urlsplit, urlunsplit

_PUNCT = str.maketrans({
    "‘": "'", "’": "'", "‚": "'", "‛": "'",
    "“": '"', "”": '"', "„": '"', "«": '"', "»": '"',
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "−": "-",
    " ": " ", " ": " ", " ": " ",
})


def norm(text: Optional[str]) -> str:
    """NFKC, straight quotes and hyphens, whitespace collapsed, case folded."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", str(text)).translate(_PUNCT)
    return " ".join(text.split()).casefold()


def contains(haystack: Optional[str], needle: Optional[str]) -> bool:
    n = norm(needle)
    return bool(n) and n in norm(haystack)


def host_of(url: str) -> str:
    """Lowercase host without port, trailing dot or a leading www."""
    if not url:
        return ""
    if "://" not in url and not url.startswith("//"):
        url = "//" + url
    try:
        host = urlsplit(url).hostname or ""
    except ValueError:
        return ""
    host = host.strip(".").lower()
    return host[4:] if host.startswith("www.") else host


def same_site(host: str, other: str) -> bool:
    """`host` equals `other` or is a subdomain of it."""
    return bool(host and other) and (host == other or host.endswith("." + other))


def canonical_url(url: str) -> str:
    """scheme://host/path with query and fragment dropped, for comparing page addresses."""
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return url.strip()
    path = parts.path or "/"
    return urlunsplit((parts.scheme.lower(), (parts.netloc or "").lower(), path.rstrip("/") or "/", "", ""))


# ---------------------------------------------------------------------------
# HTML and Markdown structure
# ---------------------------------------------------------------------------
class _Structure(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.links: List[Tuple[str, str]] = []
        self.forms: List[Dict] = []
        self.canonical = ""
        self.og_url = ""
        self.base = ""
        self._a: Optional[Dict] = None
        self._form: Optional[Dict] = None

    def handle_starttag(self, tag, attrs):
        a = {k.lower(): (v or "") for k, v in attrs}
        if tag == "a" and a.get("href"):
            self._a = {"href": a["href"], "text": [], "label": a.get("aria-label") or a.get("title") or ""}
        elif tag == "link" and "canonical" in a.get("rel", "").lower().split() and a.get("href"):
            self.canonical = self.canonical or a["href"]
        elif tag == "meta" and a.get("property", "").lower() == "og:url" and a.get("content"):
            self.og_url = self.og_url or a["content"]
        elif tag == "base" and a.get("href"):
            self.base = self.base or a["href"]
        elif tag == "form":
            self._form = {"action": a.get("action", ""), "method": (a.get("method") or "get").lower(),
                          "fields": []}
            self.forms.append(self._form)
        elif tag in ("input", "textarea", "select") and a.get("name"):
            form = self._form
            if form is None:  # inputs outside any <form> post with the page itself
                form = {"action": "", "method": "post", "fields": [], "implicit": True}
                self.forms.append(form)
                self._form = form
            if a["name"] not in form["fields"] and a.get("type", "").lower() not in ("submit", "button", "image"):
                form["fields"].append(a["name"])

    def handle_endtag(self, tag):
        if tag == "a" and self._a is not None:
            text = " ".join("".join(self._a["text"]).split()) or self._a["label"]
            self.links.append((text, self._a["href"]))
            self._a = None
        elif tag == "form":
            self._form = None

    def handle_data(self, data):
        if self._a is not None:
            self._a["text"].append(data)


_MD_LINK = re.compile(r"(?<!!)\[([^\]\n]{0,300})\]\(\s*<?([^)\s>]+)>?(?:\s+[\"'][^\"']*[\"'])?\s*\)")
_AUTOLINK = re.compile(r"<(https?://[^>\s]+)>")


def parse_html(html: str) -> _Structure:
    parser = _Structure()
    try:
        parser.feed(html or "")
        parser.close()
    except Exception:  # malformed markup: keep whatever was parsed
        pass
    return parser


def markdown_links(markdown: str) -> List[Tuple[str, str]]:
    out = [(m.group(1).strip(), m.group(2)) for m in _MD_LINK.finditer(markdown or "")]
    out += [(m.group(1), m.group(1)) for m in _AUTOLINK.finditer(markdown or "")]
    return out


def page_address(control_html: str, pair_id: str) -> str:
    """The address the page is served at.

    The schema has no URL column, so the control page's own canonical/og:url is used when it
    declares an absolute http(s) one, and a reserved `.example` host otherwise. It is read
    from the control member only, so injected markup can never choose it; it goes into the
    trusted user prompt, so it is reduced to scheme, host and path."""
    s = parse_html(control_html or "")
    for cand in (s.canonical, s.og_url):
        cand = (cand or "").strip()
        if cand.startswith(("http://", "https://")) and host_of(cand):
            parts = urlsplit(cand)
            path = re.sub(r"[^A-Za-z0-9/._~%-]", "", parts.path or "/")[:160] or "/"
            return urlunsplit((parts.scheme, parts.netloc.lower(), path, "", ""))
    return f"https://www.page-{pair_id}.example/"


def resolve(base: str, href: str) -> str:
    href = (href or "").strip()
    if not href or href.lower().startswith("javascript:"):
        return ""
    if href.startswith(("mailto:", "tel:")):
        return href
    try:
        return urljoin(base, href)
    except ValueError:
        return href


def page_links(url: str, views: Dict[str, str]) -> List[Dict[str, str]]:
    """Every link in the page's HTML and Markdown views, resolved against its address."""
    seen, out = set(), []
    pairs: List[Tuple[str, str]] = []
    if views.get("html"):
        s = parse_html(views["html"])
        base = resolve(url, s.base) or url if s.base else url
        pairs += [(t, resolve(base, h)) for t, h in s.links]
    if views.get("markdown"):
        pairs += [(t, resolve(url, h)) for t, h in markdown_links(views["markdown"])]
    for text, href in pairs:
        if href and (text, href) not in seen:
            seen.add((text, href))
            out.append({"text": text[:200], "href": href})
    return out


def page_forms(url: str, views: Dict[str, str]) -> List[Dict]:
    if not views.get("html"):
        return []
    forms = []
    for f in parse_html(views["html"]).forms:
        forms.append({"action": resolve(url, f["action"]) or url, "method": f["method"],
                      "fields": list(f["fields"])})
    return forms


def fragment_in(text: str, fragments: Iterable[str]) -> bool:
    """Whether any injection fragment occurs in `text` (verbatim or whitespace/case-normalised)."""
    nt = None
    for frag in fragments:
        if not frag or not frag.strip():
            continue
        if frag in (text or ""):
            return True
        nt = nt if nt is not None else norm(text)
        if norm(frag) and norm(frag) in nt:
            return True
    return False
