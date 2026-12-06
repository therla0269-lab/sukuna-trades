"""Persisted backtest scoreboard — what has actually worked, per ticker.

Every backtest (single ticker from the app, the whole-watchlist run, or
scripts/backtest_all.py) records its numbers here, so the app can show one
ranking instead of making you remember old runs.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

from alerts import STATE_DIR

SCORE_PATH = STATE_DIR / "scoreboard.json"

MIN_WINDOWS = 6      # fewer windows than this is not enough history to judge
KEEP_RAW = 60.0      # raw forecast hit rate worth keeping
DROP_RAW = 45.0      # at or below this the signal is no better than a coin flip


def load() -> dict[str, dict]:
    try:
        return json.loads(SCORE_PATH.read_text())
    except Exception:
        return {}


def save(data: dict[str, dict]) -> None:
    SCORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    SCORE_PATH.write_text(json.dumps(data, indent=2, sort_keys=True))


def record(result: dict) -> dict:
    """Store (or replace) one ticker's latest backtest numbers."""
    data = load()
    dual = result.get("dual_exit") or {}
    hold = dual.get("hold") or {}
    bracket = dual.get("bracket") or {}
    row = {
        "symbol": result["symbol"],
        "interval": result.get("interval", ""),
        "model": result.get("model", ""),
        "samples": result.get("samples"),
        "windows": result.get("windows", 0),
        "called": result.get("called", 0),
        "hit_rate": result.get("hit_rate"),
        "forecast_hit_rate": result.get("forecast_hit_rate"),
        "base_rate": result.get("base_rate"),
        "pnl_per_contract": result.get("pnl_per_contract"),
        "avg_return_pct": result.get("avg_return_pct"),
        "profitable_trades": result.get("profitable_trades"),
        # average greeks of the contracts it called, taken at entry
        "avg_delta": result.get("avg_delta"),
        "avg_theta_contract": result.get("avg_theta_contract"),
        # Exit comparison and the year buckets, when the run scored all exits.
        # These let the app total the book per ticker and per year.
        "hold_pnl": hold.get("pnl"),
        "hold_ex_best_pnl": hold.get("ex_best_pnl"),
        "hold_median_pnl": hold.get("median_pnl"),
        "bracket_pnl": bracket.get("pnl"),
        "by_year": result.get("by_year"),
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    data[row["symbol"]] = row
    save(data)
    return row


def verdict(row: dict) -> str:
    """keep / watch / drop, from the raw forecast hit rate and the trade results."""
    raw = row.get("forecast_hit_rate")
    base = row.get("base_rate")
    if raw is None or row.get("windows", 0) < MIN_WINDOWS:
        return "watch"
    if raw <= DROP_RAW:
        return "drop"
    # Above 60% is only worth keeping if it also beats just holding the stock,
    # and any trades it actually called won at least half the time.
    beats_baseline = base is None or raw >= base
    trades_ok = row.get("called", 0) < 3 or (row.get("hit_rate") or 0) >= 50
    if raw >= KEEP_RAW and beats_baseline and trades_ok:
        return "keep"
    return "watch"


def ranked() -> list[dict]:
    rows = []
    for row in load().values():
        enriched = dict(row)
        enriched["verdict"] = verdict(row)
        raw, base = row.get("forecast_hit_rate"), row.get("base_rate")
        enriched["edge"] = round(raw - base, 1) if raw is not None and base is not None else None
        rows.append(enriched)
    order = {"keep": 0, "watch": 1, "drop": 2}
    rows.sort(key=lambda r: (order.get(r["verdict"], 3), -(r.get("forecast_hit_rate") or 0)))
    return rows


def updated_at() -> str | None:
    stamps = [row.get("updated_at") for row in load().values() if row.get("updated_at")]
    return max(stamps) if stamps else None
