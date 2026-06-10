"""Symbol → asset_class categorical map for ML feature `asset_class`.

VENDORED from back-test repo `scripts/ml_export_crypto_trades_v3_retrace.py`
(the `CRYPTO_CLASS` dict). Must stay in sync — the ML model was trained
with these exact (symbol → class) labels; a mismatch silently routes a
signal to the wrong categorical bucket at inference.

The training categorical encoder learned 4 classes:
    major | midcap | meme | other

Unknown symbols return `"other"` to match the back-test `.get(symbol, "other")`
pattern. The model handles the `"other"` category natively (it appears in
training as the fallback for any not-explicitly-classified coin).
"""
from __future__ import annotations

# Source of truth — keep in lockstep with back-test exporter.
CRYPTO_CLASS: dict[str, str] = {
    # Majors (high market cap, mature)
    "BTCUSDT":   "major",
    "ETHUSDT":   "major",
    "SOLUSDT":   "major",
    "XRPUSDT":   "major",
    "BNBUSDT":   "major",
    "ADAUSDT":   "major",
    "AVAXUSDT":  "major",
    "DOTUSDT":   "major",
    "LINKUSDT":  "major",
    "LTCUSDT":   "major",
    # Mid-caps / DeFi / utility
    "TRXUSDT":     "midcap",
    "UNIUSDT":     "midcap",
    "AAVEUSDT":    "midcap",
    "ENAUSDT":     "midcap",
    "ONDOUSDT":    "midcap",
    "JUPUSDT":     "midcap",
    "XLMUSDT":     "midcap",
    "HBARUSDT":    "midcap",
    "POLUSDT":     "midcap",
    "FETUSDT":     "midcap",
    "RENDERUSDT":  "midcap",
    # Memecoins
    "DOGEUSDT":      "meme",
    "MOODENGUSDT":   "meme",
    "WIFUSDT":       "meme",
    "ORDIUSDT":      "meme",
    "1000BONKUSDT":  "meme",
    "1000PEPEUSDT":  "meme",
    "TRUMPUSDT":     "meme",
    "HYPEUSDT":      "meme",
    "1000SHIBUSDT":  "meme",
}


def asset_class_for(symbol: str) -> str:
    """Return `"major" | "midcap" | "meme" | "other"` for any symbol."""
    return CRYPTO_CLASS.get(symbol, "other")
