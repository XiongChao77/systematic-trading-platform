"""Credential-derived routing keys shared by live trading and history."""

import hashlib
from pathlib import Path


API_KEY_FILES = {
    "binance": ("hmac_api_key", "binance_api_key"),
    "bitget": ("apikey",),
    "bybit": ("hmac_api_key",),
}


def execution_account_id(venue: str, api_key: str) -> str:
    if not api_key:
        raise ValueError(f"Missing {venue} API key")
    digest = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]
    return f"api-key-{digest}" if venue == "bybit" else digest


def resolve_crypto_account_id(venue: str, directory: str | Path) -> str:
    for filename in API_KEY_FILES[venue]:
        path = Path(directory) / filename
        if path.is_file():
            key = path.read_text(encoding="utf-8").strip()
            if key:
                return execution_account_id(venue, key)
    raise ValueError(f"No usable {venue} API key in {directory}")
