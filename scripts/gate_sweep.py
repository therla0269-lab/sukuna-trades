"""Daily-candle gate sweep: forecast each backtest window once, then replay
several entry-gate settings over the same forecasts.

Usage:
    ALERT_STATE_DIR=/tmp/state_bt python scripts/gate_sweep.py build
    ALERT_STATE_DIR=/tmp/state_bt python scripts/gate_sweep.py sweep
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import app  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

CACHE = Path(os.environ.get("BT_CACHE", "/tmp/bt_windows.pkl"))
INTERVAL = os.environ.get("BT_INTERVAL", "1d")
MODEL = "mini"
SAMPLES = 3
WINDOWS = int(os.environ.get("BT_WINDOWS", "30"))
BARS = int(os.environ.get("BT_BARS", "1000"))
SYMBOLS = [x for x in os.environ.get("BT_SYMBOLS", "").split(",") if x]


def build() -> None:
    rows = []
    for symbol in (SYMBOLS or app.watchlist()):
        t0 = time.time()
        ctx = min(app.MODELS[MODEL][2], app.LOOKBACK)
        df = app.fetch_candles(symbol, INTERVAL, min(BARS, ctx * 4))
        min_history = 120
        usable = max(1, (len(df) - min_history) // app.PRED_LEN - 1)
        windows = max(1, min(WINDOWS, usable))
        for k in range(windows):
            end = len(df) - app.PRED_LEN * (windows - k)
            known = df.iloc[:end].reset_index(drop=True)
            future = df.iloc[end:end + app.PRED_LEN].reset_index(drop=True)
            if len(known) < min_history or len(future) < app.PRED_LEN:
                continue
            fc = app.forecast_frame(known, symbol, INTERVAL, MODEL, SAMPLES)
            rows.append({
                "symbol": symbol,
                "fc": fc,
                "entry_ms": int(known["open_ms"].iloc[-1]),
                "bars": future[["open_ms", "high", "low", "close"]].to_dict("records"),
            })
        print(f"{symbol}: {windows} windows in {time.time() - t0:.0f}s", flush=True)
    if CACHE.exists():
        rows = pickle.loads(CACHE.read_bytes()) + rows
    CACHE.write_bytes(pickle.dumps(rows))
    print("cached", len(rows), "windows")


def replay(row: dict, gates: dict) -> dict:
    fc = row["fc"]
    bars = row["bars"]
    symbol = row["symbol"]
    signal = app.build_signal_from(fc, gates)
    entry = float(fc["last_close"])
    actual_move = (float(bars[-1]["close"]) / entry - 1) * 100
    out = {
        "action": signal["action"],
        "predicted_move": signal["expected_change_pct"],
        "actual_move": actual_move,
        "lean_right": (signal["expected_change_pct"] > 0) == (actual_move > 0),
        "correct": None,
        "pnl": None,
        "outcome": "no trade",
    }
    if signal["action"] in ("CALL", "PUT"):
        side = signal["action"]
        exit_spot = float(bars[-1]["close"])
        exit_ms = int(bars[-1]["open_ms"]) + app.INTERVAL_MS[INTERVAL]
        outcome = "expired"
        for bar in bars:
            hit = None
            if side == "CALL":
                if float(bar["low"]) <= signal["stop"]:
                    hit = "stop"
                elif float(bar["high"]) >= signal["target"]:
                    hit = "target"
            else:
                if float(bar["high"]) >= signal["stop"]:
                    hit = "stop"
                elif float(bar["low"]) <= signal["target"]:
                    hit = "target"
            if hit:
                outcome = hit
                exit_spot = float(signal["stop"] if hit == "stop" else signal["target"])
                exit_ms = int(bar["open_ms"]) + app.INTERVAL_MS[INTERVAL]
                break
        out["outcome"] = outcome
        out["correct"] = actual_move > 0 if side == "CALL" else actual_move < 0
        strike = app._nearest_strike(entry, app._strike_step(entry))
        vol = app.implied_vol(fc, INTERVAL)
        expiry_dt = app._entry_expiry(row["entry_ms"], INTERVAL)
        kind = "C" if side == "CALL" else "P"
        entry_p = max(app._option_value(entry, strike, expiry_dt, row["entry_ms"], vol, kind), 0.01)
        exit_p = max(app._option_value(exit_spot, strike, expiry_dt, exit_ms, vol, kind), 0.0)
        out["pnl"] = round((exit_p - entry_p) * 100, 2)
    return out


def sweep() -> None:
    rows = pickle.loads(CACHE.read_bytes())
    sets = json.loads(Path(sys.argv[2]).read_text()) if len(sys.argv) > 2 else {}
    for name, gates in sets.items():
        merged = app.clean_gates(gates)
        windows = called = wins = 0
        leans = lean_right = 0
        base_up = 0
        pnl = 0.0
        per = {}
        for row in rows:
            r = replay(row, merged)
            windows += 1
            base_up += 1 if r["actual_move"] > 0 else 0
            if abs(r["predicted_move"]) >= 0.05:
                leans += 1
                lean_right += 1 if r["lean_right"] else 0
            if r["action"] in ("CALL", "PUT"):
                called += 1
                wins += 1 if r["correct"] else 0
                pnl += r["pnl"] or 0.0
                s = per.setdefault(row["symbol"], [0, 0, 0.0])
                s[0] += 1
                s[1] += 1 if r["correct"] else 0
                s[2] += r["pnl"] or 0.0
        print(f"\n{name}: {json.dumps(gates)}")
        print(f"  windows {windows}  calls {called} ({100 * called / windows:.0f}%)  win rate "
              f"{100 * wins / called if called else 0:.0f}%  pnl/contract {pnl:,.0f}")
        print(f"  raw forecast {100 * lean_right / leans if leans else 0:.1f}% vs base rate "
              f"{100 * base_up / windows:.1f}%")
        print("  per ticker calls/wins/pnl:",
              {k: f"{v[0]}/{v[1]}/{v[2]:,.0f}" for k, v in sorted(per.items())})


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    else:
        sweep()
