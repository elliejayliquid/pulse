"""Recognize LLM failures the human has to fix: no credits, a bad key, no model access.

Every client stores the provider's exception text in `last_error`, and the
SDKs format it the same way ("Error code: 402 - {...}"), so this reads that
string instead of each SDK's exception classes. What each provider sends:

  OpenRouter      402  "...exceed your available credits..." / "Insufficient credits"
  Anthropic       400  invalid_request_error "Your credit balance is too low..."
  OpenAI          429  type/code "insufficient_quota" (a plain 429 is a rate limit: not ours)
  Bedrock         403  AccessDeniedException; 400/404 "...marked by provider as Legacy..."
  any             401  bad or missing key

Transient errors (rate limits, 5xx, timeouts) return None: they pass by themselves.
"""

import re

CREDITS = "credits"
AUTH = "auth"
MODEL_ACCESS = "model_access"

_CREDIT_PATTERNS = (
    r"\b402\b",
    r"insufficient_quota",
    r"credit balance is too low",
    r"(exceed|insufficient|out of|no) (your )?(available )?credits",
    r"payment required",
)
_AUTH_PATTERNS = (
    r"error code: 401\b",
    r"\b401 unauthorized",
    r"authentication_error",
    r"invalid (x-)?api[ -_]?key",
    r"incorrect api key",
    r"no auth credentials",
    r"user not found",  # OpenRouter's reply for a deleted key
)
_MODEL_ACCESS_PATTERNS = (
    r"accessdeniedexception",
    r"(don't|do not|doesn't|does not) have access to the model",
    r"marked by provider as legacy",
)

_PROVIDER_LABELS = {
    "openrouter": "OpenRouter",
    "anthropic": "Anthropic",
    "bedrock": "AWS Bedrock",
    "openai": "OpenAI",
    "openai_responses": "OpenAI",
}

_TOP_UP_HINTS = {
    "openrouter": "openrouter.ai → Credits",
    "anthropic": "console.anthropic.com → Billing",
    "openai": "platform.openai.com → Billing",
    "openai_responses": "platform.openai.com → Billing",
}


def classify_llm_error(error: str | None) -> str | None:
    """CREDITS, AUTH, MODEL_ACCESS, or None for anything else (incl. transient errors)."""
    text = (error or "").lower()
    if not text:
        return None
    for kind, patterns in ((CREDITS, _CREDIT_PATTERNS), (AUTH, _AUTH_PATTERNS),
                           (MODEL_ACCESS, _MODEL_ACCESS_PATTERNS)):
        if any(re.search(p, text) for p in patterns):
            return kind
    return None


def provider_label(provider_type: str | None) -> str:
    return _PROVIDER_LABELS.get((provider_type or "").lower(), "the model provider")


def describe_llm_error(kind: str, provider_type: str | None, ai_name: str) -> str:
    """One plain sentence for the human: what broke and what fixes it."""
    ptype = (provider_type or "").lower()
    label = provider_label(ptype)
    if kind == CREDITS:
        hint = _TOP_UP_HINTS.get(ptype)
        where = f" ({hint})" if hint else ""
        return (f"⚠️ OUT OF CREDITS: {ai_name}'s {label} account has run out of credits, "
                f"so heartbeats and replies will fail until it's topped up{where}.")
    if kind == AUTH:
        return (f"⚠️ API KEY: {label} rejected {ai_name}'s API key. Check the key in "
                f"{ai_name}'s .env (it may be missing, wrong or revoked).")
    if kind == MODEL_ACCESS:
        return (f"⚠️ MODEL ACCESS: {label} won't serve {ai_name}'s model to this account "
                f"(access denied or retired model). Check the model's access or switch models.")
    return ""
