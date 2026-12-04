"""Compare exit rules on the same cached forecasts.

Every window in the cache was forecast once, so the entry (and therefore the
signal) is identical across the rules; only the way the trade is closed changes:

  current   1.5x ATR stop and 2x ATR target (what the app does today)
  hold      no stop, no target — close at the end of the 24-candle horizon
  trailing  no target, a 1.5x ATR stop that ratchets up behind the best price
  time      close halfway through the horizon (12 candles), no stop

Results are reported both as the option P&L the app already models (same
Black-Scholes pricing) and as the plain signed stock move, so the conclusion
does not depend on the pricing model.

Usage:
    ALERT_STATE_DIR=/tmp/state_bt python scripts/exit_rules.py /tmp/hfull.pkl /tmp/bt_windows.pkl
"""
from __future__ import annotations

import json
import os
import pickle
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import app  # noqa: E402

STOP_MULT = 1.5
TARGET_MULT = 2.0
TIME_FRAC = 0.5


def load(path: str) -> list[dict]:
    return pickle.loads(Path(path).read_bytes())


def exit_current(side: str, sig: dict, bars: list[dict], iv: str) -> tuple[float, int, str]:
    """The app's rule: stop first, then target, inside each candle."""
    for bar in bars:
        if side == "CALL":
            if bar["low"] <= sig["stop"]:
                return sig["stop"], int(bar["open_ms"]) + app.INTERVAL_MS[iv], "stop"
            if bar["high"] >= sig["target"]:
                return sig["target"], int(bar["open_ms"]) + app.INTERVAL_MS[iv], "target"
        else:
            if bar["high"] >= sig["stop"]:
                return sig["stop"], int(bar["open_ms"]) + app.INTERVAL_MS[iv], "stop"
            if bar["low"] <= sig["target"]:
                return sig["target"], int(bar["open_ms"]) + app.INTERVAL_MS[iv], "target"
    return float(bars[-1]["close"]), int(bars[-1]["open_ms"]) + app.INTERVAL_MS[iv], "expired"


def exit_hold(side: str, sig: dict, bars: list[dict], iv: str) -> tuple[float, int, str]:
    return float(bars[-1]["close"]), int(bars[-1]["open_ms"]) + app.INTERVAL_MS[iv], "horizon"


def exit_trailing(side: str, sig: dict, bars: list[dict], atr_abs: float, iv: str) -> tuple[float, int, str]:
    """A stop that only ever moves in the trade's favour, never against it."""
    step = STOP_MULT * atr_abs
    best = float(sig["entry"])
    for bar in bars:
        if side == "CALL":
            best = max(best, float(bar["high"]))
            trail = best - step
            if float(bar["low"]) <= trail:
                return trail, int(bar["open_ms"]) + app.INTERVAL_MS[iv], "trail"
        else:
            best = min(best, float(bar["low"]))
            trail = best + step
            if float(bar["high"]) >= trail:
                return trail, int(bar["open_ms"]) + app.INTERVAL_MS[iv], "trail"
    return float(bars[-1]["close"]), int(bars[-1]["open_ms"]) + app.INTERVAL_MS[iv], "horizon"


def exit_time(side: str, sig: dict, bars: list[dict], iv: str, frac: float = TIME_FRAC) -> tuple[float, int, str]:
    k = max(1, int(round(len(bars) * frac)))
    bar = bars[min(k, len(bars)) - 1]
    return float(bar["close"]), int(bar["open_ms"]) + app.INTERVAL_MS[iv], f"time-{k}"


RULES = ("current", "hold", "trailing", "time")


def price(side: str, entry: float, exit_spot: float, exit_ms: int, row: dict, sig: dict):
    """Option P&L for one contract, priced exactly like the app's backtest."""
    strike = app._nearest_strike(entry, app._strike_step(entry))
    vol = app.implied_vol(row["fc"], row["fc"]["interval"])
    expiry_dt = app._entry_expiry(row["entry_ms"], row["fc"]["interval"])
    kind = "C" if side == "CALL" else "P"
    entry_p = max(app._option_value(entry, strike, expiry_dt, row["entry_ms"], vol, kind), 0.01)
    exit_p = max(app._option_value(exit_spot, strike, expiry_dt, exit_ms, vol, kind), 0.0)
    return (exit_p - entry_p) * 100, (exit_p / entry_p - 1) * 100


def run(paths: list[str], extra_gates: dict | None = None) -> None:
    rows: list[dict] = []
    for path in paths:
        rows.extend(load(path))
    print(f"{len(rows)} cached windows from {', '.join(paths)}")

    by_interval: dict[str, list[dict]] = {}
    for row in rows:
        by_interval.setdefault(row["fc"]["interval"], []).append(row)

    for interval, group in sorted(by_interval.items()):
        results = {rule: [] for rule in RULES}
        called = 0
        base_up = 0
        for row in group:
            sig = app.build_signal_from(row["fc"], extra_gates)
            base_up += 1 if float(row["bars"][-1]["close"]) > sig["entry"] else 0
            if sig["action"] not in ("CALL", "PUT"):
                continue
            called += 1
            side = sig["action"]
            atr_abs = sig["atr_pct"] / 100 * sig["entry"]
            exits = {
                "current": exit_current(side, sig, row["bars"], interval),
                "hold": exit_hold(side, sig, row["bars"], interval),
                "trailing": exit_trailing(side, sig, row["bars"], atr_abs, interval),
                "time": exit_time(side, sig, row["bars"], interval),
            }
            for rule, (spot, ms, reason) in exits.items():
                pnl, ret = price(side, sig["entry"], spot, ms, row, sig)
                move = (spot / sig["entry"] - 1) * 100 * (1 if side == "CALL" else -1)
                results[rule].append({
                    "symbol": row["symbol"], "side": side, "reason": reason,
                    "pnl": pnl, "ret": ret, "move": move,
                })
        print(f"\n=== {interval}: {len(group)} windows, {called} live-gate calls "
              f"({100 * called / max(len(group), 1):.0f}%), base up-rate {100 * base_up / max(len(group), 1):.0f}%")
        print(f"{'rule':9} {'trades':>6} {'win%':>5} {'pnl/ctr':>9} {'avg ret%':>9} "
              f"{'avg move%':>10} {'best':>8} {'worst':>8} {'reasons'}")
        for rule in RULES:
            t = results[rule]
            if not t:
                print(f"{rule:9}  no trades")
                continue
            wins = len([x for x in t if x["pnl"] > 0])
            total = sum(x["pnl"] for x in t)
            reasons = {}
            for x in t:
                reasons[x["reason"]] = reasons.get(x["reason"], 0) + 1
            print(f"{rule:9} {len(t):6d} {100 * wins / len(t):5.1f} {total:9,.0f} "
                  f"{statistics.mean(x['ret'] for x in t):9.1f} "
                  f"{statistics.mean(x['move'] for x in t):10.2f} "
                  f"{max(x['pnl'] for x in t):8,.0f} {min(x['pnl'] for x in t):8,.0f}  "
                  f"{json.dumps(reasons)}")
        # Average P&L per trade matters when the rules close at different times.
        print("  per-trade: " + "  ".join(
            f"{rule} {sum(x['pnl'] for x in results[rule]) / len(results[rule]):,.0f}"
            for rule in RULES if results[rule]))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    extra = json.loads(os.environ.get("EXIT_GATES", "{}")) or None
    run(args or ["/tmp/hfull.pkl", "/tmp/bt_windows.pkl"], extra)
