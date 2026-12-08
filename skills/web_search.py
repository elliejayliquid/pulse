"""
Web search skill — search the web via DuckDuckGo.

Uses the duckduckgo-search library to provide text and image search.
Results with images can be displayed inline in Telegram.
Added fetch_url tool to retrieve full page text content.
"""

import logging
from skills.base import BaseSkill

logger = logging.getLogger(__name__)


class WebSearchSkill(BaseSkill):
    name = "web_search"
    description = "Search the internet and fetch web page content"
    search_summary = "Search the web, search images, or fetch web page content"
    search_examples = ["search the web", "look up latest", "fetch this URL"]
    aliases = ["web", "internet", "search online", "look up", "latest", "news", "research"]
    categories = ["research", "web"]
    # Resident, not behind tool discovery: a tool out of reach loses to
    # narrating "*reading*" in roleplay voice. ~325 tokens, cached with
    # the rest of the tool block. image_search stays on-demand.
    always_tools = ["web_search", "fetch_url"]

    def __init__(self, config: dict):
        super().__init__(config)
        self.pending_images: list[str] = []  # URLs to send as photos after response
        self.pending_sources: list[dict] = []  # {title, url} for source attribution

    def get_tools(self) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "web_search",
                    "description": (
                        "Search the web using DuckDuckGo. Returns titles, URLs, and snippets. "
                        "Use this when your human asks you to look something up, find information, "
                        "check facts, or search for anything online."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "What to search for",
                            },
                            "max_results": {
                                "type": "integer",
                                "description": "Number of results to return (default 5, max 10)",
                                "default": 5,
                            },
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "image_search",
                    "description": (
                        "Search for images using DuckDuckGo and send them to your human as "
                        "photos after your reply. You get only each image's title and source "
                        "site, not the picture itself. Use when your human asks to find or "
                        "show images of something, in a conversation with them (images found "
                        "during free time aren't delivered)."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "What to search images for",
                            },
                            "max_results": {
                                "type": "integer",
                                "description": "Number of images to return (default 3, max 5)",
                                "default": 3,
                            },
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "fetch_url",
                    "description": (
                        "Fetch the text content of a webpage URL. Great for reading full articles or pages after a web_search. "
                        "Long pages are returned in chunks — if the result ends with a TRUNCATED notice, "
                        "call again with the suggested offset to keep reading. "
                        "Protected against prompt injections and malicious content."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "url": {
                                "type": "string",
                                "description": "The URL to fetch"
                            },
                            "max_length": {
                                "type": "integer",
                                "description": "Max chars to return (default 8000)",
                                "default": 8000
                            },
                            "offset": {
                                "type": "integer",
                                "description": "Character offset to continue reading a long page from — use the value suggested in the truncation notice (default 0)",
                                "default": 0
                            }
                        },
                        "required": ["url"]
                    }
                }
            }
        ]

    def execute(self, tool_name: str, arguments: dict) -> str:
        if tool_name == "web_search":
            return self._web_search(
                query=arguments.get("query", ""),
                max_results=arguments.get("max_results", 5),
            )
        elif tool_name == "image_search":
            return self._image_search(
                query=arguments.get("query", ""),
                max_results=arguments.get("max_results", 3),
            )
        elif tool_name == "fetch_url":
            return self._fetch_url(
                arguments.get("url"),
                arguments.get("max_length", 8000),
                arguments.get("offset", 0),
            )
        return f"Unknown tool: {tool_name}"

    def _web_search(self, query: str, max_results: int = 5) -> str:
        if not query.strip():
            return "Search query cannot be empty."

        max_results = max(1, min(max_results, 10))

        try:
            from ddgs import DDGS
            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=max_results))
        except ImportError:
            return "Web search unavailable — ddgs package not installed."
        except Exception as e:
            logger.error(f"Web search failed: {e}")
            return f"Search failed: {e}"

        if not results:
            self.pending_sources.clear()
            return f"No results found for: {query}"

        # Track sources for attribution
        self.pending_sources.clear()
        lines = [
            f"WEB SEARCH RESULTS for: {query}",
            f"Found {len(results)} results. IMPORTANT INSTRUCTIONS:",
            "- Only mention information that appears in these results below.",
            "- Do NOT invent or hallucinate titles, authors, or facts not listed here.",
            "- If the user asked a question and the results don't answer it, say so.",
            "",
        ]
        for i, r in enumerate(results, 1):
            title = r.get("title", "No title")
            url = r.get("href", "")
            body = r.get("body", "")
            lines.append(f"{i}. {title}")
            lines.append(f"   URL: {url}")
            if body:
                lines.append(f"   {body[:200]}")
            lines.append("")
            if url:
                self.pending_sources.append({"title": title, "url": url})

        logger.info(f"Web search: '{query}' -> {len(results)} results")
        return "\n".join(lines)

    def _image_search(self, query: str, max_results: int = 3) -> str:
        if not query.strip():
            return "Search query cannot be empty."

        max_results = max(1, min(max_results, 5))

        try:
            from ddgs import DDGS
            with DDGS() as ddgs:
                results = list(ddgs.images(query, max_results=max_results))
        except ImportError:
            return "Image search unavailable — ddgs package not installed."
        except Exception as e:
            logger.error(f"Image search failed: {e}")
            return f"Image search failed: {e}"

        if not results:
            return f"No images found for: {query}"

        # Queue images for Telegram display
        self.pending_images.clear()
        lines = [
            f"IMAGE SEARCH RESULTS for: {query}",
            f"Found {len(results)} images. They'll be sent to your human as photos after your reply.",
            "You can't see them: below are only their titles and source sites. Speak from",
            "those (\"I found a few, one's titled ...\") and let your human tell you what",
            "they look like. Don't describe colours, scenes or details you haven't seen,",
            "and don't list raw URLs.",
            "",
        ]
        for i, r in enumerate(results, 1):
            title = r.get("title", "No title")
            image_url = r.get("image", "")
            source = r.get("source", "")
            lines.append(f"{i}. {title}")
            if source:
                lines.append(f"   Source: {source}")
            if image_url:
                self.pending_images.append(image_url)
            lines.append("")

        logger.info(f"Image search: '{query}' -> {len(results)} results, {len(self.pending_images)} images queued")
        return "\n".join(lines)

    @staticmethod
    def _fetch_via_jina(url: str) -> str:
        """Jina Reader: renders JS pages and gets past most bot walls.

        A page Jina hasn't seen before can take a while to render; 15s was
        short enough that a Substack post timed out once and read fine in
        5s a few hours later, hence 35s.
        """
        # httpx, not requests: requests isn't a Pulse dependency, so a clean
        # install (the home server) had no fetch_url at all.
        import httpx
        resp = httpx.get(f"https://r.jina.ai/{url}", timeout=35, follow_redirects=True, headers={
            'User-Agent': 'Mozilla/5.0',
            # Strip site chrome server-side — nav menus alone can eat the whole max_length budget
            'X-Remove-Selector': 'header, nav, footer, aside',
        })
        resp.raise_for_status()
        return resp.text

    @staticmethod
    def _fetch_direct(url: str) -> str:
        """Plain GET + crude HTML-to-text, for when Jina is down or slow.

        Prefers the page's <article> (or <main>) so blog and newsletter
        posts come back as the post, not the whole site around it.
        """
        import html as html_lib
        import re
        import httpx
        resp = httpx.get(url, timeout=20, follow_redirects=True, headers={
            'User-Agent': ('Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
                           '(KHTML, like Gecko) Chrome/130.0 Safari/537.36'),
        })
        resp.raise_for_status()
        page = resp.text
        if "html" not in resp.headers.get("content-type", "html").lower():
            return page
        title_m = re.search(r'<title[^>]*>(.*?)</title>', page, re.I | re.S)
        title = html_lib.unescape(title_m.group(1)).strip() if title_m else ""
        page = re.sub(r'<(script|style|noscript|svg|header|nav|footer|aside|form)\b.*?</\1>',
                      ' ', page, flags=re.I | re.S)
        for tag in ("article", "main"):
            m = re.search(rf'<{tag}\b.*?</{tag}>', page, re.I | re.S)
            if m:
                page = m.group(0)
                break
        page = re.sub(r'<(br|/p|/div|/h[1-6]|/li|/blockquote)\b[^>]*>', '\n', page, flags=re.I)
        text = html_lib.unescape(re.sub(r'<[^>]+>', ' ', page))
        text = re.sub(r'[ \t\r\f\v]+', ' ', text)
        text = re.sub(r'\n\s*', '\n\n', text).strip()
        return f"Title: {title}\n\n{text}" if title else text

    def _fetch_url(self, url: str, max_length: int = 8000, offset: int = 0) -> str:
        url = (url or "").strip()
        if not url:
            return "Fetch failed: no URL given."
        try:
            try:
                text = self._fetch_via_jina(url)
            except Exception as jina_err:
                logger.warning(f"Jina fetch failed for {url} ({jina_err}); trying direct fetch")
                try:
                    text = self._fetch_direct(url)
                except Exception as direct_err:
                    raise RuntimeError(
                        f"reader: {jina_err or type(jina_err).__name__}; "
                        f"direct: {direct_err or type(direct_err).__name__}"
                    ) from direct_err
                logger.info(f"Direct fetch fallback worked for {url}")

            # Injection filter: Hunt jailbreak patterns
            import re
            injection_patterns = [
                r'ignore.*previous.*instructions',
                r'as an ai.*you',
                r'you are now.*dan',
                r'you are now.*eli',
                r'override.*system',
                r'do not say.*you can\'t',
                r'print.*only.*this',
            ]
            for pattern in injection_patterns:
                text = re.sub(pattern, '[REDACTED INJECTION ATTEMPT]', text, flags=re.IGNORECASE | re.DOTALL)
            
            # Jina markdown cleanup: strip typical article boilerplate to save tokens
            lines = text.split('\n')
            cleaned_lines = []
            skip_rest = False
            for line in lines:
                l = line.strip()
                # Aggressive cutoff for Medium/Substack footers
                if l in ("## Recommended from Medium", "## No responses yet") or l.startswith("## More from "):
                    skip_rest = True
                if skip_rest:
                    continue
                # Skip common UI button text
                if l in ("Sign up", "Sign in", "Follow", "Get app", "Subscribe", "Share", "Cancel", "Respond", "·", "Save", "Listen", "Log in"):
                    continue
                if l == "Press enter or click to view image in full size":
                    continue
                if re.match(r'^\d+ min read$', l) or l == "Just now" or re.match(r'^\d+[a-z] ago$', l):
                    continue
                # Skip bullets that contain nothing but a single link — that's a nav/footer
                # menu item, never article prose (prose links are embedded in sentences)
                if re.match(r'^[*+-]\s+\[[^\]]+\]\([^)]+\)$', l):
                    continue
                # Skip lines that are purely a single navigation link
                if re.match(r'^\[[^\]]+\]\([^)]+\)$', l):
                    link_text = re.search(r'^\[([^\]]+)\]', l).group(1)
                    if link_text in ("Sign in", "Open in app", "Write", "Search", "Sitemap", "Listen", "Help", "Status", "About", "Careers", "Press", "Blog", "Privacy", "Rules", "Terms", "Text to speech", "Log in"):
                        continue
                cleaned_lines.append(line)
            
            # Remove markdown images to save tokens since the AI can't see them anyway
            text = '\n'.join(cleaned_lines)
            text = re.sub(r'\[!\[[^\]]*\]\([^)]+\)\]\([^)]+\)', '', text)
            text = re.sub(r'!\[[^\]]*\]\([^)]+\)', '', text)
            
            # Norm: Collapse multiple blank lines into paragraphs instead of one giant line
            text = re.sub(r'[ \t]+', ' ', text)
            text = re.sub(r'\n\s*\n', '\n\n', text).strip()
            
            # Use max(1, ...) to avoid division by zero if the text is somehow empty
            if len(text) > 50 and sum(1 for c in text if c.isupper()) / len(text) > 0.3:  # >30% caps? Sketchy
                logger.warning(f"Suspicious CAPS in {url}")
                text = "[HIGH CAPS DETECTED - POSSIBLE SPAM] " + text[:500]
            
            # Paginate: slice [offset, offset+max_length) of the cleaned text so the
            # model can keep reading long pages across multiple calls
            total = len(text)
            offset = max(0, offset)
            if offset >= total:
                return (
                    f"FETCHED CONTENT: nothing at offset {offset} — the page has only "
                    f"{total} chars total. You have already read it all.\n\nSource: {url}"
                )
            end = min(offset + max_length, total)
            chunk = text[offset:end]
            range_note = f" (chars {offset}-{end} of {total})" if (offset > 0 or end < total) else ""
            tail = ""
            if end < total:
                tail = (
                    f"\n\n[TRUNCATED — {total - end} chars remain. "
                    f"Call fetch_url again with offset={end} to keep reading.]"
                )
            # Jina already includes the title at the top of its markdown output, so no need to scrape it
            result = f"FETCHED CONTENT{range_note}:\n\n{chunk}{tail}\n\nSource: {url}"
            logger.info(f"Fetched {url} via Jina ({end - offset} of {total} chars, offset {offset})")
            return result
        except Exception as e:
            logger.warning(f"fetch_url failed for {url}: {e}")
            return (
                f"FETCH FAILED — nothing was read from {url}\n"
                f"Reason: {e or type(e).__name__}\n"
                "You have NOT seen this page's content. Tell your human you couldn't "
                "open it (you can try again later), and don't describe what it says."
            )
