import base64
import hashlib
from html.parser import HTMLParser
import io
import re
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import parse_qs, unquote, urlencode, urljoin, urlparse, urlunparse

import httpx
from PIL import Image


MAX_IMAGE_BYTES = 15 * 1024 * 1024

DEFAULT_BROWSER_HEADERS: Dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/125.0.0.0 Safari/537.36"
    ),
    "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

_SENSITIVE_QUERY_KEYS = {
    "token",
    "api_key",
    "apikey",
    "secret",
    "password",
    "passwd",
    "auth",
    "key",
    "signature",
    "sig",
}

_DATA_URI_RE = re.compile(
    r"^data:(?P<mime>image/[a-zA-Z0-9.+-]+)(?:;[^,]*)?;base64,(?P<data>.+)$",
    re.IGNORECASE | re.DOTALL,
)


class _HtmlImageExtractor(HTMLParser):
    """Lightweight HTML parser extracting page title and candidate preview image URLs."""

    def __init__(self) -> None:
        super().__init__()
        self.og_images: List[str] = []
        self.twitter_images: List[str] = []
        self.link_images: List[str] = []
        self.img_srcs: List[str] = []
        self._in_title = False
        self._title_parts: List[str] = []

    @property
    def title(self) -> Optional[str]:
        joined = "".join(self._title_parts).strip()
        return " ".join(joined.split()) if joined else None

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        tag_l = tag.lower()
        attr_map = {k.lower(): (v or "").strip() for k, v in attrs if k}
        if tag_l == "title":
            self._in_title = True
        elif tag_l == "meta":
            prop = (attr_map.get("property") or attr_map.get("name") or "").lower()
            content = attr_map.get("content", "")
            if content:
                if prop in ("og:image", "og:image:url", "og:image:secure_url"):
                    self.og_images.append(content)
                elif prop in ("twitter:image", "twitter:image:src"):
                    self.twitter_images.append(content)
        elif tag_l == "link":
            rel = attr_map.get("rel", "").lower()
            href = attr_map.get("href", "")
            if href and "image_src" in rel.split():
                self.link_images.append(href)
        elif tag_l == "img":
            src = attr_map.get("src") or attr_map.get("data-src") or ""
            if src and not src.lower().startswith("data:image/svg"):
                self.img_srcs.append(src)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._title_parts.append(data)


def sanitize_url_for_metadata(raw_url: str) -> str:
    """Strip sensitive query parameters before storing a URL in item metadata."""
    parsed = urlparse(raw_url)
    if not parsed.query:
        return raw_url
    pairs = parse_qs(parsed.query, keep_blank_values=True)
    cleaned = [
        (k, v)
        for k, vals in pairs.items()
        if k.lower() not in _SENSITIVE_QUERY_KEYS
        for v in vals
    ]
    new_query = urlencode(cleaned)
    return urlunparse(parsed._replace(query=new_query))


def unwrap_image_url(raw_url: str) -> Tuple[str, Dict[str, Any]]:
    """
    Unwraps Google Images / Bing viewer links (e.g. google.com/imgres?imgurl=...)
    into the direct target image URL and optional provenance metadata.
    """
    url = raw_url.strip()
    extra_meta: Dict[str, Any] = {}
    if url.lower().startswith("data:"):
        return url, {"source_type": "data_uri"}

    parsed = urlparse(url)
    host = (parsed.netloc or "").lower()
    path = (parsed.path or "").lower()
    qs = parse_qs(parsed.query)

    if "google." in host:
        if path.startswith("/imgres") and qs.get("imgurl"):
            target = unquote(qs["imgurl"][0]).strip()
            if qs.get("imgrefurl"):
                extra_meta["source_page_url"] = sanitize_url_for_metadata(
                    unquote(qs["imgrefurl"][0]).strip()
                )
            return target, extra_meta
        if path.startswith("/url") and (qs.get("url") or qs.get("q")):
            target = unquote((qs.get("url") or qs.get("q"))[0]).strip()
            return target, extra_meta

    if "bing." in host and qs.get("mediaurl"):
        target = unquote(qs["mediaurl"][0]).strip()
        return target, extra_meta

    return url, extra_meta


def extract_html_image_and_title(html_text: str, base_url: str) -> Tuple[Optional[str], Optional[str]]:
    """Extract the primary preview image URL (og:image / twitter:image / img) and page title."""
    parser = _HtmlImageExtractor()
    parser.feed(html_text[:300_000])
    candidates = parser.og_images + parser.twitter_images + parser.link_images + parser.img_srcs
    for candidate in candidates:
        resolved = urljoin(base_url, candidate.strip())
        parsed = urlparse(resolved)
        if parsed.scheme in ("http", "https") or resolved.lower().startswith("data:image/"):
            return resolved, parser.title
    return None, parser.title


def _decode_data_uri_image(data_uri: str) -> Image.Image:
    match = _DATA_URI_RE.match(data_uri.strip())
    if not match:
        raise ValueError("Unsupported or malformed data:image URI; expected base64-encoded image.")
    raw_bytes = base64.b64decode(match.group("data"), validate=False)
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise ValueError(f"Image exceeds maximum allowed size of {MAX_IMAGE_BYTES // (1024 * 1024)} MB.")
    with Image.open(io.BytesIO(raw_bytes)) as img:
        return img.convert("RGB")


def _open_image_bytes(content: bytes) -> Image.Image:
    if len(content) > MAX_IMAGE_BYTES:
        raise ValueError(f"Image exceeds maximum allowed size of {MAX_IMAGE_BYTES // (1024 * 1024)} MB.")
    with Image.open(io.BytesIO(content)) as img:
        return img.convert("RGB")


async def fetch_image_from_url(
    raw_url: str,
    http_client: httpx.AsyncClient,
) -> Tuple[Image.Image, Dict[str, Any]]:
    """
    Resolve and download an image from a direct image URL, Google Images share URL,
    base64 data URI, or HTML webpage (via og:image / twitter:image fallback).
    """
    resolved_url, extra_meta = unwrap_image_url(raw_url)
    if resolved_url.lower().startswith("data:"):
        image = _decode_data_uri_image(resolved_url)
        return image, extra_meta

    parsed = urlparse(resolved_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Unsupported image URL scheme: '{resolved_url}'. Use http(s) or data:image.")

    response = await http_client.get(resolved_url, timeout=15.0)
    response.raise_for_status()

    content = response.content
    content_type = ""
    headers = getattr(response, "headers", None)
    if headers is not None and hasattr(headers, "get"):
        content_type = str(headers.get("content-type", "")).lower()

    final_url = str(getattr(response, "url", resolved_url)) or resolved_url
    final_parsed = urlparse(final_url)

    looks_like_html = "text/html" in content_type or "application/xhtml" in content_type
    if not looks_like_html and content[:64].lstrip().lower().startswith((b"<!doctype html", b"<html")):
        looks_like_html = True

    if looks_like_html:
        html_text = content[:300_000].decode("utf-8", errors="replace")
        extracted_img_url, page_title = extract_html_image_and_title(html_text, final_url)
        if not extracted_img_url:
            raise ValueError("URL points to an HTML page with no extractable og:image or preview image.")
        extra_meta.setdefault("source_page_url", sanitize_url_for_metadata(final_url))
        if page_title:
            extra_meta["page_title"] = page_title
        if extracted_img_url.lower().startswith("data:"):
            image = _decode_data_uri_image(extracted_img_url)
            return image, extra_meta
        img_resp = await http_client.get(extracted_img_url, timeout=15.0)
        img_resp.raise_for_status()
        image = _open_image_bytes(img_resp.content)
        img_final_url = str(getattr(img_resp, "url", extracted_img_url)) or extracted_img_url
        extra_meta["source_url"] = sanitize_url_for_metadata(img_final_url)
        extra_meta["source_domain"] = urlparse(img_final_url).netloc or final_parsed.netloc
        return image, extra_meta

    image = _open_image_bytes(content)
    extra_meta["source_url"] = sanitize_url_for_metadata(final_url)
    if final_parsed.netloc:
        extra_meta["source_domain"] = final_parsed.netloc
    return image, extra_meta


def generate_item_id_from_url(
    raw_url: str,
    prefix: str = "web",
    used_ids: Optional[Set[str]] = None,
) -> str:
    """Create a readable, collision-free item_id from a URL or data URI."""
    resolved_url, _ = unwrap_image_url(raw_url)
    digest = hashlib.sha256(raw_url.encode("utf-8")).hexdigest()[:6]
    clean_prefix = re.sub(r"[^a-zA-Z0-9_-]+", "_", (prefix or "web").strip()).strip("_") or "web"

    slug = ""
    if not resolved_url.lower().startswith("data:"):
        parsed = urlparse(resolved_url)
        leaf = parsed.path.rstrip("/").split("/")[-1] if parsed.path else ""
        stem = re.sub(r"\.[a-zA-Z0-9]{1,5}$", "", leaf)
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", stem).strip("_")[:24]

    base_id = f"{clean_prefix}_{slug}_{digest}" if slug else f"{clean_prefix}_{digest}"
    candidate = base_id
    counter = 2
    while used_ids is not None and candidate in used_ids:
        candidate = f"{base_id}_{counter}"
        counter += 1
    if used_ids is not None:
        used_ids.add(candidate)
    return candidate


def parse_links_input(raw_links: str | List[str]) -> List[str]:
    """Parse newline/whitespace/comma-separated links while preserving data:image URIs."""
    if isinstance(raw_links, list):
        candidates = [str(item).strip() for item in raw_links]
    else:
        candidates = []
        for line in str(raw_links).splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.lower().startswith("data:image/"):
                candidates.append(stripped)
            else:
                for token in re.split(r"[\s,]+", stripped):
                    if token.strip():
                        candidates.append(token.strip())
    deduped: List[str] = []
    seen: Set[str] = set()
    for link in candidates:
        if link and link not in seen:
            seen.add(link)
            deduped.append(link)
    return deduped
