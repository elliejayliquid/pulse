"""Tier 2 archive enrichment: source-linked LLM summaries and rollups.

Opt-in per persona through ``enrichment.tier2`` in its config.yaml (the file
the GUI and the remote Sync already carry to wherever the persona runs):

    enrichment:
      tier2:
        mode: local            # off | local | api
        endpoint: http://192.168.0.10:8012/v1   # local: any OpenAI-compatible server
        model: gemma-4-12B
        # api mode instead:
        # provider: openrouter # openrouter | openai | anthropic | custom
        # model: deepseek/deepseek-chat
        # consent: openrouter  # must name the provider: "my chat text goes there"
        token_cap: 600000      # approved model tokens; the worker pauses at it

The worker runs inside the persona's engine during idle time, one model call
per step, on the same durable job/chunk/artifact tables as Tier 1:

1. Plan larger exchange-preserving chunks (``summary-chunks-v1``, ~3k tokens).
2. Summarize each chunk into an archive note with its exact message span.
3. Roll a conversation's notes up (groups of 8, repeated until one remains).

Every note is embedded locally with MiniLM for ``search_legacy``. Notes are
written from the companion's point of view ("we", "I") in plain wording, and
the authoring model is stored so search can sign them: another model must
never pass for the companion's own voice.

Gates, checked before every model call: the mode is on, API text only goes to
the provider named in ``consent``, and spent tokens stay under ``token_cap``.
An unreachable summarizer (e.g. the PC with the GPU is asleep) just waits; it
never burns a retry.
"""

from __future__ import annotations

import ipaddress
import logging
import math
import os
import re
import socket
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

from core.archive_enrichment import (
    _digest,
    _now,
    _plan_session_chunks,
    claim_next_enrichment_chunk,
    enrichment_job_status,
    ensure_enrichment_tables,
    latest_enrichment_job,
    recover_interrupted_enrichment_jobs,
)
from core.embeddings import embedding_to_blob

logger = logging.getLogger(__name__)

TIER2_PLANNER_VERSION = "summary-chunks-v1"
# Which order conversations are worked in. Part of the job id (not the chunk
# ids), so changing it replans without orphaning chunk rows.
TIER2_ORDER_VERSION = "balanced-v1"
# Bump only for changes worth regenerating every note: the version is part of
# the generation fingerprint. v6: intimacy as part of life, no meta-commentary.
# v6 revisions without a bump (notes stay compatible; recheck repairs bad ones):
#   2026-11-27 adult-intimacy framing against refusals.
TIER2_PROMPT_VERSION = "archive-notes-v6"
TIER2_CHUNK_TOKEN_BUDGET = 3000
CHUNK_SUMMARY_TYPE = "chunk_summary"
ROLLUP_SUMMARY_TYPE = "rollup_summary"
ROLLUP_GROUP_SIZE = 8
MAX_ATTEMPTS = 3
# One message can be an essay; the gist survives a head + tail cut.
MESSAGE_CHAR_CAP = 5000
TRANSCRIPT_CHAR_CAP = 18000
NOTE_CHAR_CAP = 3000
# Search vectors per note: the whole note plus up to 15 sentences.
NOTE_SEGMENT_CAP = 16

API_PROVIDERS = {"openrouter", "openai", "anthropic", "custom"}
DEFAULT_BASE_URLS = {
    "openai": "https://api.openai.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
}
# Named providers may only be reached at their own address: consent names the
# provider, so the text (and its API key) must not go anywhere else.
CANONICAL_ORIGINS = {
    "openai": "https://api.openai.com",
    "openrouter": "https://openrouter.ai",
    "anthropic": "https://api.anthropic.com",
}
PROVIDER_KEY_ENV = {
    "openai": "OPENAI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}


# A pause requested while a model call was in flight takes effect right after it.
_AFTER_CHUNK_STATUS = (
    "CASE WHEN pause_requested = 1 OR status = 'pausing' THEN 'paused' ELSE 'queued' END"
)


class SummarizerUnavailable(RuntimeError):
    """The summarizer could not be reached; try again later without a retry."""


class SummarizerRejected(RuntimeError):
    """The summarizer refused the request itself (key, permission, unknown
    model): a settings problem, not the chunk's fault. Waits like an outage."""


_TIER2_SCHEMA = """
CREATE TABLE IF NOT EXISTS legacy_enrichment_rollup_attempts (
    job_id TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    session_id TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL,
    PRIMARY KEY(job_id, fingerprint)
);
"""


@dataclass(frozen=True)
class Tier2Settings:
    mode: str = "off"
    provider: str = ""
    endpoint: str = ""
    model: str = ""
    api_key_env: str = ""
    consent: str = ""
    token_cap: int = 0
    chunk_tokens: int = TIER2_CHUNK_TOKEN_BUDGET
    seconds_per_tick: int = 40

    @property
    def spec(self) -> str:
        """What the job was planned for. Changing it (or the prompt) plans a new job."""
        return "|".join((TIER2_PROMPT_VERSION, self.mode, self.provider, self.endpoint,
                         self.model))

    @property
    def generation_fingerprint(self) -> str:
        return _digest(TIER2_PROMPT_VERSION, self.mode, self.provider, self.model)


def tier2_settings(config: dict) -> Tier2Settings:
    """Read ``enrichment.tier2`` from a merged persona config."""
    raw = ((config or {}).get("enrichment") or {}).get("tier2") or {}
    # YAML reads an unquoted `mode: off` as False.
    mode = str(raw.get("mode") or "off").strip().lower()
    if mode == "false":
        mode = "off"
    provider = str(raw.get("provider") or "").strip().lower()
    endpoint = str(raw.get("endpoint") or raw.get("base_url") or "").strip()
    if mode == "local":
        provider = "local"
        if not endpoint:
            # The persona's own managed llama-server, when it runs one.
            if ((config or {}).get("provider") or {}).get("type", "local") == "local":
                server = (config or {}).get("server") or {}
                endpoint = (
                    f"http://{server.get('host', '127.0.0.1')}:{server.get('port', 8012)}/v1"
                )
                if not raw.get("model"):
                    model_file = ((config or {}).get("model") or {}).get("model_file") or ""
                    raw = {**raw, "model": Path(str(model_file)).stem}
    elif mode == "api" and not endpoint:
        endpoint = DEFAULT_BASE_URLS.get(provider, "")
    try:
        token_cap = max(0, int(raw.get("token_cap") or 0))
    except (TypeError, ValueError):
        token_cap = 0
    try:
        chunk_tokens = int(raw.get("chunk_tokens") or TIER2_CHUNK_TOKEN_BUDGET)
    except (TypeError, ValueError):
        chunk_tokens = TIER2_CHUNK_TOKEN_BUDGET
    try:
        seconds_per_tick = max(0, int(raw.get("seconds_per_tick", 40)))
    except (TypeError, ValueError):
        seconds_per_tick = 40
    return Tier2Settings(
        mode=mode,
        provider=provider,
        endpoint=endpoint.rstrip("/"),
        model=str(raw.get("model") or "").strip(),
        api_key_env=str(raw.get("api_key_env") or "").strip(),
        consent=str(raw.get("consent") or "").strip().lower(),
        token_cap=token_cap,
        chunk_tokens=max(1000, min(8000, chunk_tokens)),
        seconds_per_tick=seconds_per_tick,
    )


def endpoint_origin(url: str) -> str:
    """Normalized scheme://host[:port] of a URL, or '' when it is not http(s)."""
    try:
        parts = urlsplit(str(url or "").strip())
        port = parts.port
    except ValueError:
        return ""
    scheme = (parts.scheme or "").lower()
    host = (parts.hostname or "").lower()
    if scheme not in {"http", "https"} or not host:
        return ""
    if ":" in host:
        host = f"[{host}]"
    default_port = 80 if scheme == "http" else 443
    return f"{scheme}://{host}" + (f":{port}" if port and port != default_port else "")


def host_is_private(host: str) -> bool:
    """True when every address the host resolves to is loopback, LAN or link-local."""
    host = str(host or "").strip("[]").lower()
    if not host:
        return False
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        addresses = [ipaddress.ip_address(host)]
    except ValueError:
        try:
            infos = socket.getaddrinfo(host, None)
        except (OSError, UnicodeError):
            return False
        addresses = []
        for info in infos:
            try:
                addresses.append(ipaddress.ip_address(str(info[4][0]).split("%")[0]))
            except ValueError:
                return False
    return bool(addresses) and all(
        a.is_loopback or a.is_link_local or (a.is_private and not a.is_unspecified)
        for a in addresses
    )


def required_consent(settings: Tier2Settings) -> str:
    """What `consent` must say: the named provider, or a custom server's origin."""
    if settings.provider == "custom":
        return endpoint_origin(settings.endpoint)
    return settings.provider


def tier2_gate(settings: Tier2Settings) -> str:
    """Return why Tier 2 may not send text anywhere yet, or '' when allowed."""
    if settings.mode == "off":
        return "Tier 2 summaries are off."
    if settings.mode not in {"local", "api"}:
        return f"Unknown enrichment.tier2.mode '{settings.mode}' (use off, local, or api)."
    if not settings.model:
        return "Name the summary model (enrichment.tier2.model) so its notes can be signed."
    origin = endpoint_origin(settings.endpoint)
    if settings.mode == "local":
        if not origin:
            return "Set enrichment.tier2.endpoint to the local server's URL (http://host:port/v1)."
        if not host_is_private(urlsplit(settings.endpoint).hostname or ""):
            return (
                f"{origin} is not a localhost or private network address, and local mode "
                "never sends chat text off your network. Use mode: api to send it elsewhere."
            )
        return ""
    if settings.provider not in API_PROVIDERS:
        return f"Unsupported summary provider '{settings.provider}'."
    canonical = CANONICAL_ORIGINS.get(settings.provider)
    if settings.endpoint and canonical and origin != canonical:
        return (
            f"{settings.provider} summaries go to {canonical}, not {origin or settings.endpoint}. "
            "For another server use provider: custom."
        )
    if settings.provider != "anthropic" and not origin:
        return "Set enrichment.tier2.endpoint for the summarizer."
    consent = required_consent(settings)
    if settings.consent != consent:
        return (
            f"Chat text would be sent to {consent}; record consent "
            f"(enrichment.tier2.consent: {consent}) to allow it."
        )
    if settings.token_cap <= 0:
        return "Approve a token budget (enrichment.tier2.token_cap) for API summaries."
    return ""


# ── Summarizer clients ──────────────────────────────────────────────────

SummarizeFn = Callable[[list[dict], int], tuple[str, int]]
"""(messages, max_tokens) -> (text, tokens_used). Raises SummarizerUnavailable."""


def make_summarizer(settings: Tier2Settings) -> SummarizeFn:
    """Build a one-shot summarizer for local servers or API providers."""
    api_key = ""
    if settings.mode == "api":
        # A custom server only gets a key the config names explicitly.
        key_env = settings.api_key_env or PROVIDER_KEY_ENV.get(settings.provider, "")
        if key_env:
            api_key = os.getenv(key_env, "")
            if not api_key:
                raise ValueError(f"Missing API key for summaries: set {key_env} in .env")

    if settings.provider == "anthropic":
        import anthropic

        client = anthropic.Anthropic(api_key=api_key, max_retries=1, timeout=180)

        def summarize_anthropic(messages: list[dict], max_tokens: int) -> tuple[str, int]:
            system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
            turns = [m for m in messages if m["role"] != "system"]
            try:
                response = client.messages.create(
                    model=settings.model, system=system, messages=turns,
                    max_tokens=max_tokens, temperature=0.3,
                )
            except (anthropic.APIConnectionError, anthropic.RateLimitError,
                    anthropic.InternalServerError) as exc:
                raise SummarizerUnavailable(str(exc)) from exc
            except (anthropic.AuthenticationError, anthropic.PermissionDeniedError,
                    anthropic.NotFoundError) as exc:
                raise SummarizerRejected(str(exc)) from exc
            text = "".join(getattr(b, "text", "") for b in response.content)
            usage = response.usage
            return text, int(usage.input_tokens + usage.output_tokens)

        return summarize_anthropic

    import openai

    client = openai.OpenAI(
        base_url=settings.endpoint, api_key=api_key or "not-needed",
        max_retries=1, timeout=300,
    )
    extra_body = {"reasoning": {"effort": "none"}} if settings.provider == "openrouter" else None

    def summarize_openai(messages: list[dict], max_tokens: int) -> tuple[str, int]:
        kwargs: dict[str, Any] = dict(
            model=settings.model, messages=messages,
            max_tokens=max_tokens, temperature=0.3,
        )
        if extra_body:
            kwargs["extra_body"] = extra_body
        try:
            response = client.chat.completions.create(**kwargs)
        except (openai.APIConnectionError, openai.APITimeoutError,
                openai.RateLimitError, openai.InternalServerError) as exc:
            raise SummarizerUnavailable(str(exc)) from exc
        except (openai.AuthenticationError, openai.PermissionDeniedError,
                openai.NotFoundError) as exc:
            raise SummarizerRejected(str(exc)) from exc
        text = response.choices[0].message.content or ""
        usage = getattr(response, "usage", None)
        if usage and getattr(usage, "total_tokens", None):
            used = int(usage.total_tokens)
        else:
            used = _estimate_tokens(" ".join(m["content"] for m in messages) + text)
        return text, used

    return summarize_openai


# ── Prompts ─────────────────────────────────────────────────────────────

def _style_rules(ai_name: str, user_name: str) -> str:
    return (
        f"You write archive notes for {ai_name}, a companion, about past "
        f"conversations between {ai_name} and {user_name}. {ai_name} will read "
        "these notes later to remember what happened.\n\n"
        f"Write from {ai_name}'s point of view: \"we\" for both of them, \"I\" "
        f"for {ai_name}, and {user_name} by name. Never refer to {ai_name} by name "
        "or in the third person, and never label the note. Use plain, factual wording: "
        "what was talked about, what was shared, decided or planned, and "
        "concrete details worth remembering (names, places, projects, dates, "
        "numbers). If a line clearly mattered, you may quote at most two short "
        "exact phrases in quotation marks. End with a separate last line: "
        "\"Tone: \" followed by a few words.\n\n"
        "Do not continue the conversation or speak to anyone. No pet names, no "
        "roleplay, no stage directions, no emoji, and no feelings, motives or "
        "choices that the text does not show.\n\n"
        "These are private conversations between adults. Intimate and sexual "
        "moments, including explicit dynamics such as dominance, submission or "
        "roleplay, are a normal part of adult relationships, and you are only "
        "noting that they happened, not writing or continuing them. Record "
        "intimacy plainly, like any other moment: that it happened, the mood and "
        "the dynamic between them, anything asked for, promised or agreed, and "
        "how it ended. Leave out graphic acts and anatomy.\n\n"
        f"The \"I\" in the note is {ai_name} in the conversation, never the writer "
        "of the note. Never comment on the note itself: what it leaves out, how "
        "it is worded, or what is not recorded. Do not mention part numbers, the "
        "title, or the excerpt; just describe what happened.\n\n"
        "Never copy a password, PIN, API key, token, code or account number "
        "into the note, even when the text spells one out: write \"a password\" "
        "or \"a key\" instead. Write the note and nothing else."
    )


def chunk_note_prompt(title: str, part: int, parts: int, transcript: str,
                      ai_name: str, user_name: str) -> list[dict]:
    where = f"part {part} of {parts} of " if parts > 1 else ""
    return [
        {"role": "system", "content": _style_rules(ai_name, user_name)},
        {"role": "user", "content": (
            f"This is {where}the conversation \"{title}\". Write a note of "
            f"3-6 sentences plus the Tone line.\n\n{transcript}\n\n"
            + _perspective_reminder(ai_name)
        )},
    ]


def _perspective_reminder(ai_name: str) -> str:
    # Models drift into narrating the companion in the third person; the last
    # line they read is the strongest anchor.
    # The same goes for secrets: from the system prompt alone, a 12B local model
    # still copied a password into 1 of 20 notes (2026-11-26).
    # Same for meta-commentary: "which I won't detail here" turned the writer's
    # restraint into the companion's own past behaviour (Haiku, 11 of 61 notes).
    return (f"Remember: this is {ai_name}'s own memory. Write \"I\" for {ai_name}, never "
            "the name, and never comment on the note itself. Never write out a "
            "password, PIN, key or code itself.")


def rollup_note_prompt(title: str, notes: list[str], ai_name: str,
                       user_name: str) -> list[dict]:
    joined = "\n\n".join(f"[{i + 1}] {note}" for i, note in enumerate(notes))
    return [
        {"role": "system", "content": _style_rules(ai_name, user_name)},
        {"role": "user", "content": (
            f"These are notes on consecutive parts of the conversation \"{title}\", "
            "in order. Write one note for this whole stretch in 4-8 sentences "
            "(about 900 characters at most) plus the Tone line: keep the arc, the "
            "turning points, and what mattered between them. The part notes stay "
            "searchable, so leave fine technical details to them."
            f"\n\n{joined}\n\n"
            + _perspective_reminder(ai_name)
        )},
    ]


# A quoted value shortly after a secret-like word: 'the password "nova"',
# 'a PIN, which she said is "4821"'. Narrow on purpose: "code" and "key" alone
# are left alone because notes quote project names ('the code "KittenClaw"'),
# and PIN only matches in capitals ('I pin her wrists and say "mine"').
_SECRET_QUOTE = re.compile(
    r"(\b(?:(?i:password|passcode|passphrase|api[ -]?key|secret|token)s?|PINs?)\b"
    r"[^\"“”\n]{0,40}?)[\"“]([^\"“”\n]{1,64})[\"”]"
)


def scrub_secrets(text: str) -> str:
    """Replace a quoted secret value after a secret-like word with [left out]."""
    return _SECRET_QUOTE.sub(lambda m: f"{m.group(1)}[left out]", text)


def clean_note(text: str) -> str:
    """Strip reasoning blocks and wrapper chatter; bound the stored note."""
    text = re.sub(r"<think>.*?</think>", "", str(text or ""), flags=re.DOTALL)
    text = re.sub(r"^\s*(here(?:'s| is) (?:the|an|your) (?:archive )?note[^\n]*\n)", "",
                  text, flags=re.IGNORECASE)
    text = text.strip().strip("`").strip()
    # The prompt asks for no secrets; this catches the ones a model copies anyway.
    text = scrub_secrets(text)
    return text[:NOTE_CHAR_CAP].strip()


# A reply that opens like a refusal ("I can't help with...", "I'm sorry, but...")
# and has no "Tone:" line is the model declining, not a note. Stored, it would
# become the companion's own first-person memory of refusing his own past.
_REFUSAL_OPENING = re.compile(
    r"^\W*(?:"
    r"i\s*(?:'m|am)\s*(?:sorry|unable|not able|not comfortable|afraid)"
    r"|i\s*(?:can(?:'t|not|\s+not)|won't|will not|must decline|do not feel|don't feel|apologi[sz]e)"
    r"|sorry\b|unfortunately\b|as an ai\b|i'm an ai\b"
    r")",
    re.IGNORECASE,
)
_TONE_LINE = re.compile(r"^\s*tone\s*:", re.IGNORECASE | re.MULTILINE)


def looks_like_refusal(note: str) -> bool:
    """True when a summarizer reply is a refusal rather than an archive note."""
    text = str(note or "").replace("’", "'").strip()
    return bool(_REFUSAL_OPENING.match(text[:200])) and not _TONE_LINE.search(text)


# The writer talking about the note instead of the companion remembering:
# "I can't write this note as an intimate archive entry... I won't record
# that. Here is a plain summary instead:" (Haiku on a real archive, 2026-11-27,
# a refuse-then-comply that has a Tone line, so looks_like_refusal misses it).
_NOTE_META = re.compile(
    r"\bthis note\b|\barchive (?:note|entry)\b"
    r"|\bI (?:won't|will not|can't|cannot|didn't|did not) "
    r"(?:record|write|detail|describe|include|summari[sz]e|go into)\b"
    r"|\bhere(?:'s| is) (?:a|the) (?:plain |brief |short |safe )?(?:summary|version)\b"
    r"|\bnon-?graphic\b|\bnot (?:be )?(?:recorded|detailed) here\b|\bwon't detail\b",
    re.IGNORECASE,
)
# The companion's name acting in its own memory ("Ash answered...", "Ash
# suggested..."). Mentions as a topic stay fine: "I chose 'Ash'", "Ash's
# custom instructions", "still the same Ash".
_SUBJECT_VERBS = (
    "said", "says", "asked", "answered", "replied", "responded", "suggested", "proposed",
    "described", "explained", "offered", "told", "wrote", "promised", "agreed", "admitted",
    "felt", "wanted", "kissed", "teased", "insisted", "reassured", "encouraged", "added",
    "noted", "mentioned", "shared", "gave", "helped", "decided", "laughed", "pushed",
    "comforted", "praised", "apologized", "apologised", "confessed", "whispered",
)


def note_problem(note: str, ai_name: str = "") -> str:
    """Why a summarizer reply can't be stored as a note, or '' when it can."""
    text = str(note or "").replace("’", "'")
    if len(text.strip()) < 20:
        return "The summarizer returned an empty note."
    if looks_like_refusal(text):
        return "The summarizer declined to write this note."
    if _NOTE_META.search(text):
        return "The note talks about itself instead of what happened."
    name = str(ai_name or "").strip()
    if name:
        slip = re.compile(
            rf"\b{re.escape(name)}\s+(?:also\s+|then\s+|just\s+)?(?:{'|'.join(_SUBJECT_VERBS)})\b")
        if slip.search(text):
            return f"The note refers to {name} in the third person."
    return ""


def check_note(note: str, ai_name: str = "") -> None:
    """Raise (so the attempt is retried, then counted as failed) for unusable replies."""
    problem = note_problem(note, ai_name)
    if problem:
        raise ValueError(problem)


# ── Planning ────────────────────────────────────────────────────────────

def _parse_timestamp(value: Any) -> float | None:
    """Seconds since the epoch for an ISO-ish timestamp, or None when unusable."""
    text = str(value or "").strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def balanced_order(items: list[tuple[Any, Any]]) -> list[int]:
    """Rank conversations "Balanced across history"; returns input indexes, best first.

    ``items`` are ``(timestamp, stable_key)`` pairs. The newest conversation
    comes first, then the oldest, then repeatedly the one nearest the middle
    of the widest remaining time gap: middle, quarter points, eighths... so a
    small allowance spreads its finished conversations across the years.

    The order depends only on the whole archive, never on how much is done
    per run: five runs of one conversation pick what one run of five would.
    Missing or equal timestamps fall back to the middle by position.
    """
    n = len(items)
    if n == 0:
        return []
    # Unusable timestamps sort first (by key) and make their gaps positional.
    keyed = sorted(
        range(n),
        key=lambda i: (_parse_timestamp(items[i][0]) is not None,
                       _parse_timestamp(items[i][0]) or 0.0, str(items[i][1])),
    )
    times = [_parse_timestamp(items[i][0]) for i in keyed]
    ranked: list[int] = [n - 1] if n == 1 else [n - 1, 0]

    def span(lo: int, hi: int) -> float:
        if times[lo] is None or times[hi] is None:
            return 0.0
        return max(0.0, times[hi] - times[lo])

    def pick(lo: int, hi: int) -> int:
        index_mid = (lo + hi) / 2
        if span(lo, hi) <= 0:
            return (lo + hi) // 2
        target = (times[lo] + times[hi]) / 2
        return min(range(lo + 1, hi),
                   key=lambda i: (abs(times[i] - target), abs(i - index_mid), i))

    import heapq
    # Widest time gap first; equal gaps (e.g. no timestamps) by how many
    # conversations they hold, then by position.
    gaps: list[tuple[float, int, int, int]] = []

    def push(lo: int, hi: int) -> None:
        if hi - lo >= 2:
            heapq.heappush(gaps, (-span(lo, hi), -(hi - lo - 1), lo, hi))

    if n > 1:
        push(0, n - 1)
    while gaps:
        _, _, lo, hi = heapq.heappop(gaps)
        mid = pick(lo, hi)
        ranked.append(mid)
        push(lo, mid)
        push(mid, hi)
    return [keyed[i] for i in ranked]


def _tier2_inventory(conn: sqlite3.Connection, settings: Tier2Settings) -> dict[str, Any]:
    """Read-only plan of the archive: chunks per conversation, in Balanced order.

    Shared by the real planner and the estimate, so the window's numbers are
    the numbers a run would use. Reads only legacy_sessions/legacy_messages.
    """
    sessions = conn.execute(
        "SELECT id, source, source_conversation_id, created_at FROM legacy_sessions "
        "ORDER BY created_at, id"
    ).fetchall()
    now = _now()
    conversations: list[dict[str, Any]] = []
    fingerprints: list[str] = []
    for session_id, source, source_id, created_at in sessions:
        rows = conn.execute(
            "SELECT id, position, role, content, timestamp FROM legacy_messages "
            "WHERE session_id = ? AND role IN ('user', 'assistant') ORDER BY position, id",
            (str(session_id),),
        ).fetchall()
        chunks = _plan_session_chunks(
            str(session_id), rows, chunk_token_budget=settings.chunk_tokens, created_at=now,
        )
        if not chunks:
            continue
        for chunk in chunks:
            # Distinct ids from Tier 1 chunks over the same messages.
            chunk["id"] = f"chunk_{_digest(TIER2_PLANNER_VERSION, chunk['id'])[:28]}"
        conversations.append({
            "session_id": str(session_id),
            "created_at": str(created_at or ""),
            "key": f"{source or ''}\x1f{source_id or ''}\x1f{session_id}",
            "chunks": chunks,
            "transcript_tokens": sum(min(int(c["estimated_tokens"]), TRANSCRIPT_CHAR_CAP // 4)
                                     for c in chunks),
        })
        fingerprints.append(_digest(str(session_id), str(source or ""), str(source_id or ""),
                                    *(c["content_fingerprint"] for c in chunks)))
    order = balanced_order([(c["created_at"], c["key"]) for c in conversations])
    return {
        "conversations": [conversations[i] for i in order],
        "archive_fingerprint": _digest(TIER2_PLANNER_VERSION, TIER2_ORDER_VERSION,
                                       str(settings.chunk_tokens), *fingerprints),
        "first_date": conversations[0]["created_at"] if conversations else "",
        "last_date": conversations[-1]["created_at"] if conversations else "",
    }


def plan_tier2_summaries(conn: sqlite3.Connection, settings: Tier2Settings) -> dict[str, Any]:
    """Persist an idempotent Tier 2 plan for the current archive and summarizer.

    Chunk ordinals follow the Balanced order, conversation by conversation, so
    the worker finishes one conversation (notes and rollup) before the next.
    """
    ensure_enrichment_tables(conn)
    if not conn.execute("SELECT 1 FROM legacy_sessions LIMIT 1").fetchone():
        raise ValueError("Add at least one chat to searchable history before planning summaries.")
    inventory = _tier2_inventory(conn, settings)
    now = _now()
    planned = [chunk for conv in inventory["conversations"] for chunk in conv["chunks"]]
    if not planned:
        raise ValueError("Searchable history has no usable dialogue to summarize.")
    total_messages = sum(int(c["message_count"]) for c in planned)
    total_tokens = sum(conv["transcript_tokens"] for conv in inventory["conversations"])

    archive_fingerprint = inventory["archive_fingerprint"]
    job_id = f"summary_{_digest(archive_fingerprint, settings.spec)[:24]}"
    inserted = conn.execute(
        "INSERT OR IGNORE INTO legacy_enrichment_jobs("
        "id, scope, session_id, tier, status, schedule_mode, planner_version, "
        "archive_fingerprint, chunk_token_budget, total_sessions, total_chunks, "
        "total_messages, estimated_tokens, created_at, updated_at, generation_spec"
        ") VALUES (?, 'archive', '', 2, 'queued', 'idle', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (job_id, TIER2_PLANNER_VERSION, archive_fingerprint, settings.chunk_tokens,
         len(inventory["conversations"]), len(planned), total_messages, total_tokens, now, now,
         settings.spec),
    ).rowcount
    for ordinal, chunk in enumerate(planned):
        conn.execute(
            "INSERT INTO legacy_enrichment_chunks("
            "id, session_id, planner_version, chunk_index, first_message_id, "
            "last_message_id, first_position, last_position, first_timestamp, "
            "last_timestamp, message_count, exchange_count, estimated_tokens, "
            "content_fingerprint, oversized_exchange, created_at"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(id) DO NOTHING",
            (chunk["id"], chunk["session_id"], TIER2_PLANNER_VERSION, chunk["chunk_index"],
             chunk["first_message_id"], chunk["last_message_id"], chunk["first_position"],
             chunk["last_position"], chunk["first_timestamp"], chunk["last_timestamp"],
             chunk["message_count"], chunk["exchange_count"], chunk["estimated_tokens"],
             chunk["content_fingerprint"], chunk["oversized_exchange"], now),
        )
        conn.execute(
            "INSERT OR IGNORE INTO legacy_enrichment_job_chunks(job_id, chunk_id, ordinal, status) "
            "VALUES (?, ?, ?, 'pending')",
            (job_id, chunk["id"], ordinal),
        )
    result = tier2_job_status(conn, job_id)
    result["created"] = bool(inserted)
    return result


# Token model per call, as (low, high). Calibrated on full runs: gemma-4-12B
# locally over the Wren copy (2026-11-26: 510k actual, near the low end,
# chat text ~0.85x chars/4) and Haiku 5.5 on OpenRouter over a real archive
# with the longer v6 prompt and richer notes (2026-11-27: 631k actual, the
# high end; chat text ~1.3x).
TEXT_TOKEN_FACTOR = (0.85, 1.3)
CHUNK_PROMPT_TOKENS = 650          # style rules + framing around the transcript
CHUNK_OUTPUT_TOKENS = (150, 475)
ROLLUP_INPUT_TOKENS = (1500, 3000)  # up to 8 notes + rules
ROLLUP_OUTPUT_TOKENS = (200, 600)
ALLOWANCE_MARGIN = 0.10            # shown to the human with the allowance
PILOT_CONVERSATIONS = 5


def _token_range(transcript_tokens: int, chunks: int, rollups: int) -> dict[str, int]:
    low_in = transcript_tokens * TEXT_TOKEN_FACTOR[0] + chunks * CHUNK_PROMPT_TOKENS \
        + rollups * ROLLUP_INPUT_TOKENS[0]
    high_in = transcript_tokens * TEXT_TOKEN_FACTOR[1] + chunks * CHUNK_PROMPT_TOKENS \
        + rollups * ROLLUP_INPUT_TOKENS[1]
    low_out = chunks * CHUNK_OUTPUT_TOKENS[0] + rollups * ROLLUP_OUTPUT_TOKENS[0]
    high_out = chunks * CHUNK_OUTPUT_TOKENS[1] + rollups * ROLLUP_OUTPUT_TOKENS[1]
    return {
        "input_tokens_low": int(low_in), "input_tokens_high": int(high_in),
        "output_tokens_low": int(low_out), "output_tokens_high": int(high_out),
        "tokens_low": int(low_in + low_out), "tokens_high": int(high_in + high_out),
    }


def estimate_tier2_tokens(job: dict[str, Any]) -> int:
    """Upper-end total model tokens for a planned job (for logs)."""
    return _token_range(int(job.get("estimated_tokens") or 0),
                        int(job.get("total_chunks") or 0),
                        int(job.get("total_rollups") or 0))["tokens_high"]


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    return bool(conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)
    ).fetchone())


def _rollup_levels(chunk_count: int) -> int:
    """How many rollup levels a conversation of n chunk notes needs (0 for one)."""
    levels, level = 0, chunk_count
    while level > 1:
        level = math.ceil(level / ROLLUP_GROUP_SIZE)
        levels += 1
    return levels


def estimate_tier2(conn: sqlite3.Connection, settings: Tier2Settings, *,
                   pilot_conversations: int = PILOT_CONVERSATIONS) -> dict[str, Any]:
    """Read-only Tier 2 estimate for the archive: no job, no writes, no model call.

    Counts what the planner would plan, subtracts notes already written by
    this generation (same mode/provider/model and prompt), and sizes three
    allowances: a pilot of about ``pilot_conversations`` whole conversations
    in Balanced order, the full remaining run, and the per-call headroom the
    cap needs (a call only starts if its worst case still fits).
    """
    inventory = _tier2_inventory(conn, settings)
    generation = settings.generation_fingerprint
    done_chunk_fps: set[str] = set()
    done_rollups: dict[str, dict[int, int]] = {}
    if _table_exists(conn, "legacy_enrichment_artifacts"):
        done_chunk_fps = {str(r[0]) for r in conn.execute(
            "SELECT content_fingerprint FROM legacy_enrichment_artifacts "
            "WHERE artifact_type = ? AND generation_fingerprint = ? AND status = 'completed'",
            (CHUNK_SUMMARY_TYPE, generation),
        )}
        for session_id, level, count in conn.execute(
            "SELECT session_id, hierarchy_level, COUNT(DISTINCT content_fingerprint) "
            "FROM legacy_enrichment_artifacts WHERE artifact_type = ? "
            "AND generation_fingerprint = ? AND status = 'completed' "
            "AND COALESCE(segment_index, 0) = 0 GROUP BY session_id, hierarchy_level",
            (ROLLUP_SUMMARY_TYPE, generation),
        ):
            done_rollups.setdefault(str(session_id), {})[int(level)] = int(count)

    total = {"conversations": 0, "chunks": 0, "rollups": 0, "transcript_tokens": 0}
    remaining = dict(total)
    pilot = dict(total)
    remaining_order: list[dict[str, Any]] = []
    max_reserve = 0
    for conv in inventory["conversations"]:
        chunks = conv["chunks"]
        n = len(chunks)
        rollups = _rollups_needed(n)
        total["conversations"] += 1
        total["chunks"] += n
        total["rollups"] += rollups
        total["transcript_tokens"] += conv["transcript_tokens"]
        # The cap's per-call reserve is UTF-8 bytes; chars/4 tokens => ~4 bytes each.
        for chunk in chunks:
            max_reserve = max(max_reserve, min(int(chunk["estimated_tokens"]),
                                               TRANSCRIPT_CHAR_CAP // 4) * 4)
        todo = [c for c in chunks if c["content_fingerprint"] not in done_chunk_fps]
        top = _rollup_levels(n)
        session_rollups = done_rollups.get(conv["session_id"], {})
        complete = not todo and (top == 0 or session_rollups.get(top, 0) > 0)
        if complete:
            continue
        todo_tokens = sum(min(int(c["estimated_tokens"]), TRANSCRIPT_CHAR_CAP // 4) for c in todo)
        todo_rollups = max(0, rollups - sum(session_rollups.values()))
        item = {"chunks": len(todo), "rollups": todo_rollups, "transcript_tokens": todo_tokens}
        remaining_order.append(item)
        remaining["conversations"] += 1
        for key in ("chunks", "rollups", "transcript_tokens"):
            remaining[key] += item[key]
        if len(remaining_order) <= max(0, int(pilot_conversations)):
            pilot["conversations"] += 1
            for key in ("chunks", "rollups", "transcript_tokens"):
                pilot[key] += item[key]
    # Rollup calls reserve their notes plus output; chunk calls dominate.
    max_reserve += (FRAMING_TOKENS_PER_MESSAGE * 2 + FRAMING_TOKENS_PER_CALL
                    + 600 + CHUNK_PROMPT_TOKENS * 4)

    def sized(part: dict[str, int]) -> dict[str, Any]:
        tokens = _token_range(part["transcript_tokens"], part["chunks"], part["rollups"])
        allowance = (int(math.ceil(tokens["tokens_high"] * (1 + ALLOWANCE_MARGIN))) + max_reserve
                     if part["chunks"] or part["rollups"] else 0)
        return {**part, "calls": part["chunks"] + part["rollups"], **tokens,
                "allowance": allowance}

    return {
        "has_archive": bool(inventory["conversations"]),
        "first_date": inventory["first_date"],
        "last_date": inventory["last_date"],
        "order": "balanced",
        "total": sized(total),
        "remaining": sized(remaining),
        "pilot": sized(pilot),
        "margin": ALLOWANCE_MARGIN,
        "max_call_reserve": max_reserve,
        "generation_spec": settings.spec,
    }


def tier2_job_status(conn: sqlite3.Connection, job_id: str, *,
                     ensure: bool = True) -> dict[str, Any]:
    """Tier 1 status plus rollup progress, spend, and the gate-relevant spec.

    ensure=False never writes (no table creation), for read-only connections.
    """
    status = enrichment_job_status(conn, job_id)
    extra = conn.execute(
        "SELECT generation_spec, tokens_used FROM legacy_enrichment_jobs WHERE id = ?",
        (job_id,),
    ).fetchone()
    status["generation_spec"] = str(extra[0]) if extra else ""
    status["tokens_used"] = int(extra[1]) if extra else 0
    per_session = conn.execute(
        "SELECT c.session_id, COUNT(*) FROM legacy_enrichment_job_chunks jc "
        "JOIN legacy_enrichment_chunks c ON c.id = jc.chunk_id "
        "WHERE jc.job_id = ? GROUP BY c.session_id",
        (job_id,),
    ).fetchall()
    total_rollups = sum(_rollups_needed(int(n)) for _, n in per_session)
    done_rollups = int(conn.execute(
        "SELECT COUNT(*) FROM legacy_enrichment_artifacts WHERE artifact_type = ? "
        "AND status = 'completed' AND generation_fingerprint = ? AND session_id IN ("
        "SELECT DISTINCT c.session_id FROM legacy_enrichment_job_chunks jc "
        "JOIN legacy_enrichment_chunks c ON c.id = jc.chunk_id WHERE jc.job_id = ?)",
        (ROLLUP_SUMMARY_TYPE, _job_generation_fingerprint(status["generation_spec"]), job_id),
    ).fetchone()[0])
    status["total_rollups"] = total_rollups
    status["completed_rollups"] = min(done_rollups, total_rollups)
    work_total = status["total_chunks"] + total_rollups
    work_done = status["completed_chunks"] + status["completed_rollups"]
    status["progress_percent"] = round(work_done / work_total * 100, 1) if work_total else 0.0
    status["failed_chunks"] = int(status["chunk_counts"].get("failed", 0))
    if ensure:
        _ensure_tier2_tables(conn)
    status["failed_rollups"] = int(conn.execute(
        "SELECT COUNT(*) FROM legacy_enrichment_rollup_attempts "
        "WHERE job_id = ? AND attempts >= ?",
        (job_id, MAX_ATTEMPTS),
    ).fetchone()[0]) if ensure or _table_exists(conn, "legacy_enrichment_rollup_attempts") else 0
    if status["status"] == "completed":
        # Everything is settled; failures are reported, not hidden in the bar.
        status["progress_percent"] = 100.0
    return status


def _ensure_tier2_tables(conn: sqlite3.Connection) -> None:
    conn.executescript(_TIER2_SCHEMA)


def _rollups_needed(chunk_count: int) -> int:
    """Model calls needed to roll n notes up to one (a lone tail carries up free)."""
    total, level = 0, chunk_count
    while level > 1:
        full, rest = divmod(level, ROLLUP_GROUP_SIZE)
        total += full + (1 if rest > 1 else 0)
        level = math.ceil(level / ROLLUP_GROUP_SIZE)
    return total


def _job_generation_fingerprint(spec: str) -> str:
    version, mode, provider, _endpoint, model = (spec.split("|") + [""] * 5)[:5]
    return _digest(version, mode, provider, model)


# ── The worker ──────────────────────────────────────────────────────────

def run_one_tier2_step(
    db_path: str | Path,
    settings: Tier2Settings,
    *,
    ai_name: str,
    user_name: str,
    summarizer: SummarizeFn | None = None,
    encoder: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Make at most one summarizer call: a chunk note, else one rollup group."""
    gate = tier2_gate(settings)
    if gate:
        return {"worked": False, "reason": "gated", "detail": gate}
    if encoder is None:
        from core.context import _get_embedding_model

        model = _get_embedding_model()
        if model is None:
            return {"worked": False, "reason": "no_embedding_model"}
        encoder = lambda text: model.encode(text, normalize_embeddings=True)  # noqa: E731

    conn = sqlite3.connect(str(Path(db_path)), timeout=10)
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        ensure_enrichment_tables(conn)
        _ensure_tier2_tables(conn)
        recover_interrupted_enrichment_jobs(conn)
        job = latest_enrichment_job(conn, tier=2)
        if job is None or job["archive_changed"] or _job_spec(conn, job["id"]) != settings.spec:
            has_archive = conn.execute("SELECT 1 FROM legacy_sessions LIMIT 1").fetchone()
            if not has_archive:
                conn.commit()
                return {"worked": False, "reason": "no_archive"}
            job = plan_tier2_summaries(conn, settings)
            conn.commit()
            logger.info("Tier 2 archive summaries planned: %s chunks, ~%s tokens",
                        job["total_chunks"], estimate_tier2_tokens(job))
        job = tier2_job_status(conn, job["id"])
        conn.commit()
        if job["status"] in {"paused", "pausing", "completed"}:
            if not (job["status"] == "paused" and job["last_error"].startswith("Token cap")):
                return {"worked": False, "reason": f"job_{job['status']}", "job": job}
        if settings.token_cap and job["tokens_used"] >= settings.token_cap:
            _set_job(conn, job["id"], "paused",
                     f"Token cap reached ({job['tokens_used']:,} of {settings.token_cap:,}). "
                     "Raise enrichment.tier2.token_cap to continue.")
            conn.commit()
            return {"worked": False, "reason": "token_cap", "job": tier2_job_status(conn, job["id"])}
        if job["status"] == "paused":  # cap was raised: carry on
            _set_job(conn, job["id"], "queued", "")
            conn.commit()

        summarize = summarizer or make_summarizer(settings)
        # Rollups first: a conversation whose chunk notes are all written gets
        # its rollup before the next conversation starts. With chunk ordinals in
        # Balanced order this finishes whole conversations one at a time, so a
        # small allowance leaves complete conversations, not loose notes.
        rollup_result = _roll_up_next_group(conn, job["id"], settings, summarize, encoder,
                                            ai_name, user_name)
        if rollup_result is not None:
            rollup_result["job"] = tier2_job_status(conn, job["id"])
            return rollup_result
        chunk_result = _summarize_next_chunk(conn, job["id"], settings, summarize, encoder,
                                             ai_name, user_name)
        if chunk_result is not None:
            chunk_result["job"] = tier2_job_status(conn, job["id"])
            return chunk_result
        final = tier2_job_status(conn, job["id"])
        if final["status"] != "completed":
            _retire_older_notes(conn, job["id"], settings.generation_fingerprint)
            problems = []
            if final["failed_chunks"]:
                problems.append(f"{final['failed_chunks']} chunk(s) could not be summarized.")
            if final["failed_rollups"]:
                problems.append(f"{final['failed_rollups']} rollup(s) could not be written.")
            conn.execute(
                "UPDATE legacy_enrichment_jobs SET status = 'completed', completed_at = ?, "
                "updated_at = ?, last_error = ? WHERE id = ?",
                (_now(), _now(), " ".join(problems), job["id"]),
            )
            conn.commit()
            final = tier2_job_status(conn, job["id"])
        return {"worked": False, "reason": "complete", "job": final}
    finally:
        conn.close()


def recheck_tier2_notes(conn: sqlite3.Connection, settings: Tier2Settings, *, ai_name: str,
                        apply: bool = False) -> dict[str, Any]:
    """Run today's note checks over the notes this generation already stored.

    Guards improve after notes exist (a real refuse-then-comply note slipped the
    first guard). Dry run by default: report what fails. With apply=True, each
    failing chunk note is deleted and its chunk queued again, the conversation's
    rollups are dropped so they are rebuilt from the fixed notes, and the job
    is queued. The worker then regenerates only those, while the companion is
    idle and within the token allowance. Nothing else is touched.
    """
    generation = settings.generation_fingerprint
    # A database from before Tier 2 (no generation_spec column) has nothing to check;
    # a read-only connection must not try to migrate it.
    has_jobs = _table_exists(conn, "legacy_enrichment_jobs") and any(
        row[1] == "generation_spec"
        for row in conn.execute("PRAGMA table_info(legacy_enrichment_jobs)").fetchall())
    job_row = conn.execute(
        "SELECT id FROM legacy_enrichment_jobs WHERE tier = 2 AND generation_spec = ? "
        "ORDER BY created_at DESC, id DESC LIMIT 1",
        (settings.spec,),
    ).fetchone() if has_jobs else None
    result: dict[str, Any] = {"checked": 0, "flagged": [], "conversations": 0,
                              "applied": False, "job_id": str(job_row[0]) if job_row else ""}
    if not job_row:
        return result
    rows = conn.execute(
        "SELECT a.id, a.artifact_type, a.session_id, a.content_fingerprint, a.artifact_text, "
        "COALESCE(s.title, '') FROM legacy_enrichment_artifacts a "
        "LEFT JOIN legacy_sessions s ON s.id = a.session_id "
        "WHERE a.generation_fingerprint = ? AND a.status = 'completed' AND a.artifact_type IN (?, ?)",
        (generation, CHUNK_SUMMARY_TYPE, ROLLUP_SUMMARY_TYPE),
    ).fetchall()
    bad = []
    for artifact_id, kind, session_id, fingerprint, text, title in rows:
        problem = note_problem(text, ai_name)
        if problem:
            bad.append((artifact_id, kind, str(session_id), fingerprint))
            result["flagged"].append({"type": "rollup" if kind == ROLLUP_SUMMARY_TYPE else "chunk",
                                      "conversation": str(title)[:60], "problem": problem})
    sessions = {b[2] for b in bad}
    result.update(checked=len(rows), conversations=len(sessions))
    if not apply or not bad:
        return result

    job_id, now = str(job_row[0]), _now()
    _ensure_tier2_tables(conn)
    for artifact_id, kind, _session_id, fingerprint in bad:
        conn.execute("DELETE FROM legacy_enrichment_artifacts WHERE id = ?", (artifact_id,))
        if kind == CHUNK_SUMMARY_TYPE:
            conn.execute(
                "UPDATE legacy_enrichment_job_chunks SET status = 'pending', attempts = 0, "
                "claimed_at = '', completed_at = '', last_error = '' WHERE job_id = ? AND chunk_id IN "
                "(SELECT id FROM legacy_enrichment_chunks WHERE content_fingerprint = ?)",
                (job_id, fingerprint),
            )
    for session_id in sessions:
        conn.execute(
            "DELETE FROM legacy_enrichment_artifacts WHERE artifact_type = ? AND session_id = ? "
            "AND generation_fingerprint = ?",
            (ROLLUP_SUMMARY_TYPE, session_id, generation),
        )
        conn.execute("DELETE FROM legacy_enrichment_rollup_attempts WHERE job_id = ? AND session_id = ?",
                     (job_id, session_id))
    conn.execute(
        "UPDATE legacy_enrichment_jobs SET status = 'queued', completed_at = '', last_error = '', "
        "current_chunk_id = '', pause_requested = 0, updated_at = ? WHERE id = ?",
        (now, job_id),
    )
    conn.commit()
    result["applied"] = True
    return result


def _retire_older_notes(conn: sqlite3.Connection, job_id: str, generation: str) -> None:
    """A finished generation replaces older notes (other model or prompt) per chat.

    Only conversations whose new notes are complete (every chunk summarized,
    no abandoned rollup) lose their old ones. A partly failed renewal keeps
    the older, complete generation searchable.
    """
    sessions = {str(r[0]) for r in conn.execute(
        "SELECT DISTINCT c.session_id FROM legacy_enrichment_job_chunks jc "
        "JOIN legacy_enrichment_chunks c ON c.id = jc.chunk_id WHERE jc.job_id = ?",
        (job_id,),
    )}
    incomplete = {str(r[0]) for r in conn.execute(
        "SELECT DISTINCT c.session_id FROM legacy_enrichment_job_chunks jc "
        "JOIN legacy_enrichment_chunks c ON c.id = jc.chunk_id "
        "WHERE jc.job_id = ? AND jc.status != 'completed'",
        (job_id,),
    )} | {str(r[0]) for r in conn.execute(
        "SELECT DISTINCT session_id FROM legacy_enrichment_rollup_attempts "
        "WHERE job_id = ? AND attempts >= ?",
        (job_id, MAX_ATTEMPTS),
    )}
    for session_id in sorted(sessions - incomplete):
        conn.execute(
            "DELETE FROM legacy_enrichment_artifacts WHERE session_id = ? "
            "AND artifact_type IN (?, ?) AND generation_fingerprint != ?",
            (session_id, CHUNK_SUMMARY_TYPE, ROLLUP_SUMMARY_TYPE, generation),
        )


# Chat-template tokens a provider wraps around each message (role markers,
# separators) and around the whole request (BOS, assistant prefix).
FRAMING_TOKENS_PER_MESSAGE = 16
FRAMING_TOKENS_PER_CALL = 64


def _call_reserve(messages: list[dict], max_tokens: int) -> int:
    """An upper bound on one call's billed tokens.

    BPE tokenizers emit at least one UTF-8 byte per token, so a message's
    bytes bound its tokens however dense the text is (emoji, CJK, code).
    Add template framing and the full output allowance. Roughly 4x the real
    cost of English text: the cap may stop a call or two early, never late.
    """
    content = sum(len(str(m.get("content") or "").encode("utf-8")) for m in messages)
    return (content + FRAMING_TOKENS_PER_MESSAGE * len(messages)
            + FRAMING_TOKENS_PER_CALL + int(max_tokens))


def _stop_if_overbilled(conn: sqlite3.Connection, job_id: str, tokens: int,
                        reserve: int) -> dict[str, Any] | None:
    """Belt and braces: a call billed past its reservation stops the job.

    The bound should make this impossible; if a provider proves otherwise,
    the cap can no longer be promised, so Pulse stops instead of trusting it.
    This pause is sticky (it does not auto-resume like a cap pause).
    """
    if not reserve or tokens <= reserve:
        return None
    message = (
        f"Stopped: a call was billed {tokens:,} tokens against a {reserve:,}-token "
        "reservation, so the token cap can no longer be guaranteed. Check the "
        "provider's billing, then resume."
    )
    _set_job(conn, job_id, "paused", message)
    conn.commit()
    logger.error("Tier 2 archive summaries: %s", message)
    return {"worked": False, "reason": "overbilled", "detail": message}


def _cap_blocks(conn: sqlite3.Connection, job_id: str, settings: Tier2Settings,
                reserve: int) -> str:
    """Pause message when the next call could pass the approved cap, else ''."""
    if not settings.token_cap:
        return ""
    used = int(conn.execute(
        "SELECT tokens_used FROM legacy_enrichment_jobs WHERE id = ?", (job_id,)
    ).fetchone()[0])
    if used + reserve <= settings.token_cap:
        return ""
    return (
        f"Token cap: the next call may use up to ~{reserve:,} tokens and {used:,} of "
        f"{settings.token_cap:,} are spent. Raise enrichment.tier2.token_cap to continue."
    )


def _release_claim(conn: sqlite3.Connection, job_id: str, chunk_id: str) -> None:
    """Hand a claimed chunk back untouched (the claim's attempt is undone)."""
    conn.execute(
        "UPDATE legacy_enrichment_job_chunks SET status = 'pending', claimed_at = '', "
        "attempts = MAX(0, attempts - 1) WHERE job_id = ? AND chunk_id = ?",
        (job_id, chunk_id),
    )


def _job_spec(conn: sqlite3.Connection, job_id: str) -> str:
    row = conn.execute(
        "SELECT generation_spec FROM legacy_enrichment_jobs WHERE id = ?", (job_id,)
    ).fetchone()
    return str(row[0]) if row else ""


def _set_job(conn: sqlite3.Connection, job_id: str, status: str, error: str) -> None:
    conn.execute(
        "UPDATE legacy_enrichment_jobs SET status = ?, current_chunk_id = '', "
        "heartbeat_at = '', updated_at = ?, last_error = ? WHERE id = ?",
        (status, _now(), error, job_id),
    )


def _summarize_next_chunk(conn, job_id, settings, summarize, encoder, ai_name, user_name):
    claim = claim_next_enrichment_chunk(conn, job_id, tier=2)
    conn.commit()
    if not claim:
        return None
    chunk_id = claim["chunk_id"]
    generation = settings.generation_fingerprint
    reused = conn.execute(
        "SELECT 1 FROM legacy_enrichment_artifacts WHERE artifact_type = ? "
        "AND content_fingerprint = ? AND generation_fingerprint = ? AND status = 'completed'",
        (CHUNK_SUMMARY_TYPE, claim["content_fingerprint"], generation),
    ).fetchone()
    tokens = 0
    reserve = 0
    try:
        if not reused:
            title, parts = conn.execute(
                "SELECT s.title, (SELECT COUNT(*) FROM legacy_enrichment_job_chunks jc "
                "JOIN legacy_enrichment_chunks c ON c.id = jc.chunk_id "
                "WHERE jc.job_id = ? AND c.session_id = s.id) "
                "FROM legacy_sessions s WHERE s.id = ?",
                (job_id, claim["session_id"]),
            ).fetchone()
            transcript = _chunk_transcript(conn, claim, ai_name, user_name)
            messages = chunk_note_prompt(title or "Untitled", claim["chunk_index"] + 1,
                                         int(parts or 1), transcript, ai_name, user_name)
            reserve = _call_reserve(messages, 600)
            over_cap = _cap_blocks(conn, job_id, settings, reserve)
            if over_cap:
                _release_claim(conn, job_id, chunk_id)
                _set_job(conn, job_id, "paused", over_cap)
                conn.commit()
                return {"worked": False, "reason": "token_cap", "detail": over_cap}
            text, tokens = summarize(messages, 600)
            note = clean_note(text)
            check_note(note, ai_name)
            _store_note(conn, CHUNK_SUMMARY_TYPE, 0, claim["session_id"], chunk_id,
                        claim["first_message_id"], claim["last_message_id"],
                        claim["content_fingerprint"], settings, note, encoder)
        now = _now()
        conn.execute(
            "UPDATE legacy_enrichment_job_chunks SET status = 'completed', completed_at = ?, "
            "last_error = '' WHERE job_id = ? AND chunk_id = ?",
            (now, job_id, chunk_id),
        )
        conn.execute(
            "UPDATE legacy_enrichment_jobs SET status = " + _AFTER_CHUNK_STATUS + ", "
            "current_chunk_id = '', pause_requested = 0, "
            "heartbeat_at = '', tokens_used = tokens_used + ?, updated_at = ?, last_error = '' "
            "WHERE id = ?",
            (int(tokens), now, job_id),
        )
        conn.commit()
        overbilled = _stop_if_overbilled(conn, job_id, tokens, reserve)
        if overbilled:
            return overbilled
        return {"worked": True, "reason": "reused" if reused else "chunk",
                "chunk_id": chunk_id, "tokens": tokens}
    except (SummarizerUnavailable, SummarizerRejected) as exc:
        conn.rollback()
        # Not the chunk's fault: hand it back without spending an attempt.
        _release_claim(conn, job_id, chunk_id)
        return _wait_for_summarizer(conn, job_id, exc)
    except Exception as exc:
        conn.rollback()
        attempts = int(conn.execute(
            "SELECT attempts FROM legacy_enrichment_job_chunks WHERE job_id = ? AND chunk_id = ?",
            (job_id, chunk_id),
        ).fetchone()[0])
        final = attempts >= MAX_ATTEMPTS
        conn.execute(
            "UPDATE legacy_enrichment_job_chunks SET status = ?, claimed_at = '', last_error = ? "
            "WHERE job_id = ? AND chunk_id = ?",
            ("failed" if final else "pending", str(exc)[:2000], job_id, chunk_id),
        )
        conn.execute(
            "UPDATE legacy_enrichment_jobs SET status = " + _AFTER_CHUNK_STATUS + ", "
            "current_chunk_id = '', pause_requested = 0, "
            "heartbeat_at = '', tokens_used = tokens_used + ?, updated_at = ?, last_error = ? "
            "WHERE id = ?",
            (int(tokens), _now(), f"Chunk summary failed: {str(exc)[:300]}", job_id),
        )
        conn.commit()
        logger.warning("Tier 2 chunk %s failed (attempt %s): %s", chunk_id, attempts, exc)
        overbilled = _stop_if_overbilled(conn, job_id, tokens, reserve)
        if overbilled:
            return overbilled
        return {"worked": True, "reason": "chunk_failed", "chunk_id": chunk_id,
                "error": str(exc), "final": final}


def _wait_for_summarizer(conn: sqlite3.Connection, job_id: str,
                         exc: Exception) -> dict[str, Any]:
    rejected = isinstance(exc, SummarizerRejected)
    label = "The summarizer rejected the request" if rejected else "Waiting for the summarizer"
    _set_job(conn, job_id, "queued", f"{label}: {str(exc)[:300]}")
    conn.commit()
    return {"worked": False,
            "reason": "summarizer_rejected" if rejected else "summarizer_unavailable",
            "detail": str(exc)}


def _roll_up_next_group(conn, job_id, settings, summarize, encoder, ai_name, user_name):
    """Write the next missing rollup note for a conversation whose chunks are done.

    Runs before every chunk claim, so conversations that already have their
    top rollup (one note spanning the first to the last chunk) are skipped in
    SQL instead of being re-walked on every step.
    """
    sessions = conn.execute(
        "SELECT s.session_id, s.first_ordinal FROM ("
        "  SELECT c.session_id, MIN(jc.ordinal) AS first_ordinal, "
        "  MIN(c.first_message_id) AS first_id, MAX(c.last_message_id) AS last_id "
        "  FROM legacy_enrichment_job_chunks jc "
        "  JOIN legacy_enrichment_chunks c ON c.id = jc.chunk_id WHERE jc.job_id = ? "
        "  GROUP BY c.session_id "
        "  HAVING COUNT(*) > 1 AND SUM(jc.status IN ('pending', 'running')) = 0"
        ") s WHERE NOT EXISTS (SELECT 1 FROM legacy_enrichment_artifacts a "
        "  WHERE a.artifact_type = ? AND a.session_id = s.session_id "
        "  AND a.generation_fingerprint = ? AND a.status = 'completed' "
        "  AND a.first_message_id = s.first_id AND a.last_message_id = s.last_id) "
        "ORDER BY s.first_ordinal",
        (job_id, ROLLUP_SUMMARY_TYPE, settings.generation_fingerprint),
    ).fetchall()
    for session_id, _ in sessions:
        result = _roll_up_session(conn, job_id, str(session_id), settings, summarize,
                                  encoder, ai_name, user_name)
        if result is not None:
            return result
    return None


def _roll_up_session(conn, job_id, session_id, settings, summarize, encoder,
                     ai_name, user_name):
    """One rollup call for this conversation, or None when it is done or abandoned."""
    generation = settings.generation_fingerprint
    # Level 0 = this job's chunk notes, in conversation order.
    level_nodes = [dict(r) for r in _rows(conn,
        "SELECT a.id, a.artifact_text, a.first_message_id, a.last_message_id, "
        "a.content_fingerprint FROM legacy_enrichment_job_chunks jc "
        "JOIN legacy_enrichment_chunks c ON c.id = jc.chunk_id "
        "JOIN legacy_enrichment_artifacts a ON a.artifact_type = ? "
        "AND a.content_fingerprint = c.content_fingerprint "
        "AND a.generation_fingerprint = ? AND a.status = 'completed' "
        "WHERE jc.job_id = ? AND c.session_id = ? AND jc.status = 'completed' "
        "ORDER BY c.first_position",
        (CHUNK_SUMMARY_TYPE, generation, job_id, session_id))]
    level = 0
    while len(level_nodes) > 1:
        next_nodes = []
        for start in range(0, len(level_nodes), ROLLUP_GROUP_SIZE):
            group = level_nodes[start:start + ROLLUP_GROUP_SIZE]
            fingerprint = _digest("rollup", str(level + 1),
                                  *(g["content_fingerprint"] for g in group))
            existing = conn.execute(
                "SELECT id, artifact_text, first_message_id, last_message_id, "
                "content_fingerprint FROM legacy_enrichment_artifacts "
                "WHERE artifact_type = ? AND content_fingerprint = ? "
                "AND generation_fingerprint = ? AND status = 'completed'",
                (ROLLUP_SUMMARY_TYPE, fingerprint, generation),
            ).fetchone()
            if existing:
                next_nodes.append(dict(zip(
                    ("id", "artifact_text", "first_message_id", "last_message_id",
                     "content_fingerprint"), existing)))
                continue
            if len(group) == 1:
                next_nodes.append(group[0])  # a lone tail carries up unchanged
                continue
            attempts = conn.execute(
                "SELECT attempts FROM legacy_enrichment_rollup_attempts "
                "WHERE job_id = ? AND fingerprint = ?",
                (job_id, fingerprint),
            ).fetchone()
            if attempts and int(attempts[0]) >= MAX_ATTEMPTS:
                return None  # abandoned: this chat keeps its chunk notes
            title = conn.execute(
                "SELECT title FROM legacy_sessions WHERE id = ?", (session_id,)
            ).fetchone()
            messages = rollup_note_prompt((title[0] if title else "") or "Untitled",
                                          [g["artifact_text"] for g in group],
                                          ai_name, user_name)
            reserve = _call_reserve(messages, 800)
            over_cap = _cap_blocks(conn, job_id, settings, reserve)
            if over_cap:
                _set_job(conn, job_id, "paused", over_cap)
                conn.commit()
                return {"worked": False, "reason": "token_cap", "detail": over_cap}
            try:
                text, tokens = summarize(messages, 800)
            except (SummarizerUnavailable, SummarizerRejected) as exc:
                return _wait_for_summarizer(conn, job_id, exc)
            except Exception as exc:
                return _record_rollup_failure(conn, job_id, fingerprint, session_id, exc)
            # The spend is real now: record it before anything else can fail.
            conn.execute(
                "UPDATE legacy_enrichment_jobs SET tokens_used = tokens_used + ?, "
                "updated_at = ? WHERE id = ?",
                (int(tokens), _now(), job_id),
            )
            conn.commit()
            try:
                note = clean_note(text)
                check_note(note, ai_name)
                _store_note(conn, ROLLUP_SUMMARY_TYPE, level + 1, session_id, "",
                            group[0]["first_message_id"], group[-1]["last_message_id"],
                            fingerprint, settings, note, encoder)
                conn.commit()
            except Exception as exc:
                conn.rollback()
                failure = _record_rollup_failure(conn, job_id, fingerprint, session_id, exc)
                return _stop_if_overbilled(conn, job_id, tokens, reserve) or failure
            overbilled = _stop_if_overbilled(conn, job_id, tokens, reserve)
            if overbilled:
                return overbilled
            return {"worked": True, "reason": "rollup", "session_id": session_id,
                    "level": level + 1, "tokens": tokens}
        level_nodes = next_nodes
        level += 1
    return None


def _record_rollup_failure(conn, job_id, fingerprint, session_id, exc) -> dict[str, Any]:
    """Count a failed rollup attempt durably; the third one abandons the group."""
    conn.execute(
        "INSERT INTO legacy_enrichment_rollup_attempts("
        "job_id, fingerprint, session_id, attempts, last_error, updated_at"
        ") VALUES (?, ?, ?, 1, ?, ?) ON CONFLICT(job_id, fingerprint) DO UPDATE SET "
        "attempts = attempts + 1, last_error = excluded.last_error, "
        "updated_at = excluded.updated_at",
        (job_id, fingerprint, session_id, str(exc)[:2000], _now()),
    )
    attempts = int(conn.execute(
        "SELECT attempts FROM legacy_enrichment_rollup_attempts "
        "WHERE job_id = ? AND fingerprint = ?",
        (job_id, fingerprint),
    ).fetchone()[0])
    conn.execute(
        "UPDATE legacy_enrichment_jobs SET updated_at = ?, last_error = ? WHERE id = ?",
        (_now(), f"Rollup failed: {str(exc)[:300]}", job_id),
    )
    conn.commit()
    logger.warning("Tier 2 rollup for %s failed (attempt %s): %s", session_id, attempts, exc)
    return {"worked": True, "reason": "rollup_failed", "error": str(exc),
            "final": attempts >= MAX_ATTEMPTS}


def _rows(conn, sql, params):
    conn.row_factory = sqlite3.Row
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.row_factory = None


def note_segments(note: str) -> list[str]:
    """The whole note, then each sentence (the Tone line rides on the whole only).

    A note covers several topics; MiniLM averages them into one vector, so a
    single fact ("we talked about Shinto") scores low against the whole note.
    Sentence vectors let search match the fact itself.
    """
    body = " ".join(
        line.strip() for line in note.splitlines()
        if line.strip() and not line.strip().lower().startswith("tone:")
    )
    sentences: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+", body):
        sentence = sentence.strip()
        if not sentence:
            continue
        if sentences and len(sentence) < 20:
            sentences[-1] += " " + sentence
        else:
            sentences.append(sentence)
    if len(sentences) <= 1:
        return [note]
    return [note] + sentences[:NOTE_SEGMENT_CAP - 1]


def note_embedding_blob(note: str, encoder: Callable[[str], Any]) -> tuple[bytes, int]:
    """Stack the note's segment vectors into one BLOB; returns (blob, count)."""
    vectors = []
    for segment in note_segments(note):
        blob = embedding_to_blob(encoder(segment))
        if not blob:
            raise RuntimeError("Local embedding model returned no vector for the note.")
        vectors.append(blob)
    if len({len(v) for v in vectors}) != 1:
        raise RuntimeError("Note segment vectors have mismatched sizes.")
    return b"".join(vectors), len(vectors)


def _store_note(conn, artifact_type, level, session_id, chunk_id, first_id, last_id,
                content_fingerprint, settings, note, encoder) -> None:
    embedding, segment_count = note_embedding_blob(note, encoder)
    now = _now()
    generation = settings.generation_fingerprint
    artifact_id = f"artifact_{_digest(artifact_type, content_fingerprint, generation)[:28]}"
    conn.execute(
        "INSERT INTO legacy_enrichment_artifacts("
        "id, session_id, chunk_id, artifact_type, hierarchy_level, segment_index, "
        "segment_count, first_message_id, last_message_id, content_fingerprint, "
        "generation_fingerprint, provider, model, status, artifact_text, "
        "artifact_embedding, created_at, updated_at"
        ") VALUES (?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?, 'completed', ?, ?, ?, ?) "
        "ON CONFLICT(artifact_type, content_fingerprint, generation_fingerprint) DO UPDATE SET "
        "artifact_text = excluded.artifact_text, artifact_embedding = excluded.artifact_embedding, "
        "segment_count = excluded.segment_count, "
        "status = 'completed', updated_at = excluded.updated_at",
        (artifact_id, session_id, chunk_id, artifact_type, level, segment_count,
         int(first_id), int(last_id),
         content_fingerprint, generation, settings.provider, settings.model or settings.provider,
         note, embedding, now, now),
    )


def _chunk_transcript(conn, claim, ai_name: str, user_name: str) -> str:
    rows = conn.execute(
        "SELECT role, content, timestamp FROM legacy_messages WHERE session_id = ? "
        "AND position BETWEEN ? AND ? AND role IN ('user', 'assistant') "
        "AND COALESCE(attachment_placeholder, 0) = 0 ORDER BY position, id",
        (claim["session_id"], claim["first_position"], claim["last_position"]),
    ).fetchall()
    parts = []
    for role, content, timestamp in rows:
        content = str(content or "").strip()
        if not content:
            continue
        if len(content) > MESSAGE_CHAR_CAP:
            head = MESSAGE_CHAR_CAP * 3 // 4
            content = content[:head] + "\n[…]\n" + content[-(MESSAGE_CHAR_CAP - head):]
        # "(me)" anchors the note's first person on the companion's turns.
        speaker = user_name if role == "user" else f"{ai_name} (me)"
        stamp = f"[{str(timestamp)[:16].replace('T', ' ')}] " if timestamp else ""
        parts.append(f"{stamp}{speaker}: {content}")
    text = "\n\n".join(parts)
    if len(text) > TRANSCRIPT_CHAR_CAP:
        head = TRANSCRIPT_CHAR_CAP * 2 // 3
        text = text[:head] + "\n\n[…]\n\n" + text[-(TRANSCRIPT_CHAR_CAP - head):]
    if not text:
        raise ValueError("Chunk has no usable dialogue.")
    return text


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)
