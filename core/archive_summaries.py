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
TIER2_PROMPT_VERSION = "archive-notes-v5"  # v5: never copy passwords/keys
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
        "exact phrases in quotation marks. Finish with one line: \"Tone: \" "
        "followed by a few words.\n\n"
        "Do not continue the conversation or speak to anyone. No pet names, no "
        "roleplay, no stage directions, no emoji, and no feelings that are not "
        "in the text. If a stretch is intimate or explicit, say so in a few "
        "plain words without details. Do not mention part numbers, the title, "
        "the excerpt, or that this is a note; just describe what happened. "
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
    return (f"Remember: this is {ai_name}'s own memory. Write \"I\" for {ai_name}, never "
            "the name. Never write out a password, PIN, key or code itself.")


def rollup_note_prompt(title: str, notes: list[str], ai_name: str,
                       user_name: str) -> list[dict]:
    joined = "\n\n".join(f"[{i + 1}] {note}" for i, note in enumerate(notes))
    return [
        {"role": "system", "content": _style_rules(ai_name, user_name)},
        {"role": "user", "content": (
            f"These are notes on consecutive parts of the conversation \"{title}\", "
            "in order. Write one note for this whole stretch in 4-8 sentences plus "
            "the Tone line: keep the arc, the turning points, and the details "
            f"most worth remembering.\n\n{joined}\n\n"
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


# ── Planning ────────────────────────────────────────────────────────────

def plan_tier2_summaries(conn: sqlite3.Connection, settings: Tier2Settings) -> dict[str, Any]:
    """Persist an idempotent Tier 2 plan for the current archive and summarizer."""
    ensure_enrichment_tables(conn)
    sessions = conn.execute(
        "SELECT id, source, source_conversation_id FROM legacy_sessions "
        "ORDER BY created_at, id"
    ).fetchall()
    if not sessions:
        raise ValueError("Add at least one chat to searchable history before planning summaries.")
    now = _now()
    planned: list[dict[str, Any]] = []
    fingerprints: list[str] = []
    total_messages = 0
    total_tokens = 0
    for session_id, source, source_id in sessions:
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
        planned.extend(chunks)
        total_messages += sum(int(c["message_count"]) for c in chunks)
        total_tokens += sum(min(int(c["estimated_tokens"]), TRANSCRIPT_CHAR_CAP // 4)
                            for c in chunks)
        fingerprints.append(_digest(str(session_id), str(source or ""), str(source_id or ""),
                                    *(c["content_fingerprint"] for c in chunks)))
    if not planned:
        raise ValueError("Searchable history has no usable dialogue to summarize.")

    archive_fingerprint = _digest(TIER2_PLANNER_VERSION, str(settings.chunk_tokens), *fingerprints)
    job_id = f"summary_{_digest(archive_fingerprint, settings.spec)[:24]}"
    inserted = conn.execute(
        "INSERT OR IGNORE INTO legacy_enrichment_jobs("
        "id, scope, session_id, tier, status, schedule_mode, planner_version, "
        "archive_fingerprint, chunk_token_budget, total_sessions, total_chunks, "
        "total_messages, estimated_tokens, created_at, updated_at, generation_spec"
        ") VALUES (?, 'archive', '', 2, 'queued', 'idle', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (job_id, TIER2_PLANNER_VERSION, archive_fingerprint, settings.chunk_tokens,
         len(fingerprints), len(planned), total_messages, total_tokens, now, now,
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


def estimate_tier2_tokens(job: dict[str, Any]) -> int:
    """Rough total model tokens: transcripts + prompts + notes + rollups."""
    chunks = int(job.get("total_chunks") or 0)
    rollups = int(job.get("total_rollups") or 0)
    # Calibrated on a real API run (Mossling copy, 2026-11-13): chat text
    # tokenizes ~1.3x the chars/4 estimate; prompt + note add ~800 per chunk;
    # a rollup call is ~2,800 tokens.
    return int(int(job.get("estimated_tokens") or 0) * 1.3) + chunks * 800 + rollups * 2800


def tier2_job_status(conn: sqlite3.Connection, job_id: str) -> dict[str, Any]:
    """Tier 1 status plus rollup progress, spend, and the gate-relevant spec."""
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
    _ensure_tier2_tables(conn)
    status["failed_rollups"] = int(conn.execute(
        "SELECT COUNT(*) FROM legacy_enrichment_rollup_attempts "
        "WHERE job_id = ? AND attempts >= ?",
        (job_id, MAX_ATTEMPTS),
    ).fetchone()[0])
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
        chunk_result = _summarize_next_chunk(conn, job["id"], settings, summarize, encoder,
                                             ai_name, user_name)
        if chunk_result is not None:
            chunk_result["job"] = tier2_job_status(conn, job["id"])
            return chunk_result
        rollup_result = _roll_up_next_group(conn, job["id"], settings, summarize, encoder,
                                            ai_name, user_name)
        if rollup_result is not None:
            rollup_result["job"] = tier2_job_status(conn, job["id"])
            return rollup_result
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
            if len(note) < 20:
                raise ValueError("The summarizer returned an empty note.")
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
    """Write the next missing rollup note for a conversation whose chunks are done."""
    sessions = conn.execute(
        "SELECT c.session_id, MIN(jc.ordinal) FROM legacy_enrichment_job_chunks jc "
        "JOIN legacy_enrichment_chunks c ON c.id = jc.chunk_id WHERE jc.job_id = ? "
        "GROUP BY c.session_id "
        "HAVING COUNT(*) > 1 AND SUM(jc.status IN ('pending', 'running')) = 0 "
        "ORDER BY MIN(jc.ordinal)",
        (job_id,),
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
                if len(note) < 20:
                    raise ValueError("The summarizer returned an empty note.")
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
