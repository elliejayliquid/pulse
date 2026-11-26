"""Price snapshot for archive notes estimates (the Enrichment window).

Turns an estimate's token ranges into a dollar range, honestly:

- OpenRouter: prices come from its public model catalogue (no key, and no
  archive text is ever sent). The snapshot is cached with a visible
  checked-at time and can be refreshed.
- Local models: free (they run on your own hardware).
- Direct/custom providers, unknown or variable-priced models: "price
  unavailable". The token allowance stays the hard stop, and no dollar value
  is invented.

Input and output tokens are priced separately; they are never lumped
together. Credit purchase fees, tax and account discounts are outside the
estimate.
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

CATALOGUE_URL = "https://openrouter.ai/api/v1/models"
CACHE_TTL = timedelta(hours=24)
FETCH_TIMEOUT = 20
# OpenRouter's long-prompt "overrides" start at 100k+ prompt tokens; one archive
# note call is ~20k at most, so the base rate is the right one.
NOTE = ("Provider prices can change; your token allowance remains the hard stop. "
        "Credit fees, tax and account discounts are not included.")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _rate(value: Any) -> float | None:
    """A per-token USD price, or None when missing, unparseable or variable (-1)."""
    try:
        rate = float(value)
    except (TypeError, ValueError):
        return None
    return rate if rate >= 0 else None


def parse_catalogue(data: Any) -> dict[str, dict[str, float]]:
    """{model id: {input, output, request}} in USD per token / per call."""
    models: dict[str, dict[str, float]] = {}
    for entry in (data or {}).get("data") or []:
        if not isinstance(entry, dict) or not entry.get("id"):
            continue
        pricing = entry.get("pricing") or {}
        rate_in, rate_out = _rate(pricing.get("prompt")), _rate(pricing.get("completion"))
        if rate_in is None or rate_out is None:
            continue  # variable-priced routers and incomplete entries stay unpriced
        models[str(entry["id"])] = {"input": rate_in, "output": rate_out,
                                    "request": _rate(pricing.get("request")) or 0.0}
    return models


def _fetch_catalogue() -> Any:
    import httpx

    response = httpx.get(CATALOGUE_URL, timeout=FETCH_TIMEOUT,
                         headers={"Accept": "application/json"})
    response.raise_for_status()
    return response.json()


def _read_cache(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("models"), dict):
            return data
    except (OSError, ValueError):
        pass
    return {}


def _write_cache(path: Path, snapshot: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(snapshot, f)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def openrouter_snapshot(cache_path: str | Path, *, refresh: bool = False,
                        fetch: Callable[[], Any] | None = None) -> dict[str, Any]:
    """The cached OpenRouter price list, fetched when stale or on refresh.

    Returns {"models", "checked_at", "error"}. A failed fetch keeps the
    previous snapshot (with its old checked_at) and reports the error.
    """
    path = Path(cache_path)
    cached = _read_cache(path)
    checked = cached.get("checked_at", "")
    fresh = False
    if checked and not refresh:
        try:
            fresh = _now() - datetime.fromisoformat(checked) < CACHE_TTL
        except ValueError:
            fresh = False
    if fresh:
        return {"models": cached["models"], "checked_at": checked, "error": ""}
    try:
        models = parse_catalogue((fetch or _fetch_catalogue)())
        if not models:
            raise ValueError("The price list came back empty.")
        snapshot = {"models": models, "checked_at": _now().isoformat()}
        _write_cache(path, snapshot)
        return {**snapshot, "error": ""}
    except Exception as exc:  # offline, TLS, rate limit... tokens still work
        reason = f"{type(exc).__name__}: {exc}"[:200]
        return {"models": cached.get("models") or {}, "checked_at": checked,
                "error": f"Couldn't check prices: {reason}"}


def price_for(settings: dict[str, Any], *, cache_path: str | Path, refresh: bool = False,
              fetch: Callable[[], Any] | None = None) -> dict[str, Any]:
    """How archive notes with these (public) settings are priced.

    status: free (local), priced (OpenRouter list), unavailable, or off.
    Only OpenRouter API settings touch the network, and only for the price list.
    """
    mode, provider = settings.get("mode"), settings.get("provider")
    model = str(settings.get("model") or "")
    base = {"status": "unavailable", "input_per_mtok": None, "output_per_mtok": None,
            "request_fee": 0.0, "checked_at": "", "source": "", "detail": "", "note": NOTE}
    if mode == "off":
        return {**base, "status": "off", "detail": "Archive notes are off.", "note": ""}
    if mode == "local":
        return {**base, "status": "free", "input_per_mtok": 0.0, "output_per_mtok": 0.0,
                "source": "local", "detail": "Runs on your own hardware: no API cost.",
                "note": ""}
    if provider != "openrouter":
        return {**base, "detail": (f"Price unavailable for {provider or 'this provider'}: "
                                   "only token counts can be estimated.")}
    snapshot = openrouter_snapshot(cache_path, refresh=refresh, fetch=fetch)
    rates = snapshot["models"].get(model)
    out = {**base, "checked_at": snapshot["checked_at"], "source": "openrouter-catalogue"}
    if rates is None:
        detail = snapshot["error"] or (
            f"OpenRouter doesn't list a fixed price for {model or 'this model'}.")
        return {**out, "detail": detail}
    return {**out, "status": "priced",
            "input_per_mtok": rates["input"] * 1_000_000,
            "output_per_mtok": rates["output"] * 1_000_000,
            "request_fee": rates.get("request", 0.0),
            "detail": snapshot["error"]}  # a stale snapshot still prices, with a warning


def cost_range(part: dict[str, Any] | None, price: dict[str, Any]) -> dict[str, float] | None:
    """USD low/high for one estimate part (pilot, remaining, total), or None."""
    if not part or price.get("status") not in ("priced", "free"):
        return None
    rate_in = float(price["input_per_mtok"]) / 1_000_000
    rate_out = float(price["output_per_mtok"]) / 1_000_000
    fee = float(price.get("request_fee") or 0.0) * int(part.get("calls") or 0)
    low = part["input_tokens_low"] * rate_in + part["output_tokens_low"] * rate_out + fee
    high = part["input_tokens_high"] * rate_in + part["output_tokens_high"] * rate_out + fee
    return {"usd_low": round(low, 4), "usd_high": round(high, 4)}


def priced_estimate(preview: dict[str, Any], *, cache_path: str | Path, refresh: bool = False,
                    fetch: Callable[[], Any] | None = None) -> dict[str, Any]:
    """The preview with a "pricing" block: the price used and a cost range per part."""
    price = price_for(preview.get("settings") or {}, cache_path=cache_path,
                      refresh=refresh, fetch=fetch)
    estimate = preview.get("estimate") or {}
    costs = {name: cost_range(estimate.get(name), price)
             for name in ("pilot", "remaining", "total")} if estimate else {}
    return {**preview, "pricing": {**price, "costs": costs}}
