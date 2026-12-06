"""Stock signal app: Yahoo Finance candles -> Kronos forecast -> today's CALL / PUT idea.

The server scans a stock watchlist, forecasts the next 24 candles for every name
and turns each forecast into a plain-language options idea: CALL or PUT, entry,
target, stop, strike, expiry and the exact times the forecast covers.
"""
from __future__ import annotations

import math
import os
import sys
import threading
import time as _time
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote as urlquote

import json
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests
from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import alerts
import scoreboard

ROOT = Path(__file__).parent
KRONOS_DIR = Path(os.environ.get("KRONOS_DIR", ROOT / "Kronos"))

PRED_LEN = 24
HISTORY_SHOWN = 90
COLS = ["open", "high", "low", "close", "volume", "amount"]

# name -> (model repo, tokenizer repo, max context in candles)
MODELS = {
    "mini": ("NeoQuasar/Kronos-mini", "NeoQuasar/Kronos-Tokenizer-2k", 2048),
    "small": ("NeoQuasar/Kronos-small", "NeoQuasar/Kronos-Tokenizer-base", 512),
    "base": ("NeoQuasar/Kronos-base", "NeoQuasar/Kronos-Tokenizer-base", 512),
}
# Candles of history fed to the model per forecast. Cost per generated candle grows
# with this, and Kronos sets its own reference window well below the 2048 context.
LOOKBACK = max(64, int(os.environ.get("LOOKBACK", "512")))
INTERVAL_MS = {"5m": 300_000, "15m": 900_000, "1h": 3_600_000, "1d": 86_400_000}
RANGES = {"5m": "5d", "15m": "1mo", "1h": "6mo", "1d": "2y"}
# A backtest may look further back than one forecast window, so it can score more
# independent windows. Each forecast still sees only LOOKBACK candles, and Yahoo
# serves far more history than a live scan needs.
BACKTEST_RANGE = {"1d": "10y", "1h": "730d"}
BACKTEST_BARS = max(256, int(os.environ.get("BACKTEST_BARS", "2048")))
# Most sample paths decoded in one batched graph pass. Each extra path adds to the
# peak memory of the ONNX run, and the free host has 512 MB in total.
LITE_BATCH = max(1, int(os.environ.get("LITE_BATCH", "4")))
INTERVAL_LABEL = {"5m": "5 minutes", "15m": "15 minutes", "1h": "1 hour", "1d": "1 day"}

# Starting watchlist. The live list is edited in the app and stored in state/watchlist.json.
DEFAULT_WATCHLIST = {
    "NVDA": "NVIDIA",
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "TSLA": "Tesla",
    "AMD": "AMD",
    "META": "Meta Platforms",
    "AMZN": "Amazon",
    "GOOGL": "Alphabet",
    "SPY": "S&P 500 ETF",
    "QQQ": "Nasdaq 100 ETF",
    # cheaper, heavily traded names
    "SNAP": "Snap",
    "F": "Ford",
    "AAL": "American Airlines",
    "SOFI": "SoFi",
    "RIVN": "Rivian",
    "T": "AT&T",
    "PFE": "Pfizer",
    "CCL": "Carnival",
    # index ETFs (SPY and QQQ are above)
    "DIA": "Dow Jones ETF",
    "IWM": "Russell 2000 ETF",
}
_env_default = os.environ.get("DEFAULT_WATCHLIST", "").strip()
if _env_default:
    # A small host can seed a shorter starting list, e.g. DEFAULT_WATCHLIST="NVDA,AAPL".
    _known = dict(DEFAULT_WATCHLIST)
    DEFAULT_WATCHLIST = {
        s.strip().upper(): _known.get(s.strip().upper(), s.strip().upper())
        for s in _env_default.split(",") if s.strip()
    }
MAX_WATCHLIST = 30

# Scan speed. The model is small and each forecast is a chain of short ops, so a
# single-threaded worker is faster per ticker than a 2-threaded one, and running
# several tickers at once beats forecasting them one after another.
MODEL_THREADS = max(1, int(os.environ.get("MODEL_THREADS", "1")))
SCAN_WORKERS = max(1, int(os.environ.get("SCAN_WORKERS", "4")))
FETCH_WORKERS = max(1, int(os.environ.get("FETCH_WORKERS", "4")))
CANDLE_TTL_SEC = float(os.environ.get("CANDLE_TTL_SEC", "120"))
# How long a finished scan is served again instead of recomputed. A full scan
# costs minutes on a 1-core free host, so reopening the app shows the last one.
SCAN_CACHE_SEC = float(os.environ.get("SCAN_CACHE_SEC", "600"))
WATCHLIST_PATH = alerts.STATE_DIR / "watchlist.json"

YAHOO_HOSTS = ["https://query1.finance.yahoo.com", "https://query2.finance.yahoo.com"]
# Yahoo answers a plain client string; full browser User-Agents get rate limited (HTTP 429).
HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}
_last_call = 0.0
_max_concurrency = threading.Lock()

# ---------------------------------------------------------------- Kronos (optional)

KRONOS_OK = False
KRONOS_ERROR = ""
_torch = None
LITE_ENGINE = False
LitePredictor = None
Kronos = KronosPredictor = KronosTokenizer = None

try:
    if (KRONOS_DIR / "model").exists():
        sys.path.insert(0, str(KRONOS_DIR))
        import torch as _torch_mod  # noqa: F401
        from model import Kronos, KronosPredictor, KronosTokenizer  # noqa: F401

        _torch_mod.set_num_threads(MODEL_THREADS)
        _torch = _torch_mod
        KRONOS_OK = True
    else:
        KRONOS_ERROR = f"Kronos repo not found at {KRONOS_DIR}; using built-in statistics."
except Exception as exc:  # torch missing, import error, ...
    KRONOS_ERROR = f"Kronos unavailable ({exc}); using built-in statistics."

# Torch-free fallback: the same Kronos weights exported to ONNX (see lite_engine.py).
# This is what runs on small hosts, where PyTorch does not fit in memory.
if not KRONOS_OK:
    try:
        import lite_engine

        if lite_engine.available():
            LitePredictor = lite_engine.LitePredictor
            LITE_ENGINE = True
            KRONOS_OK = True
            KRONOS_ERROR = ""
        elif not KRONOS_ERROR:
            KRONOS_ERROR = "Lite Kronos graphs missing; using built-in statistics."
    except Exception as exc:
        KRONOS_ERROR = f"{KRONOS_ERROR} Lite engine unavailable ({exc}).".strip()


def pick_device() -> str:
    if _torch is None:
        return "cpu"
    if _torch.cuda.is_available():
        return "cuda:0"
    if getattr(_torch.backends, "mps", None) and _torch.backends.mps.is_available():
        return "mps"
    return "cpu"


DEVICE = pick_device()
_predictors: dict[str, Any] = {}
_cache: dict[tuple, dict] = {}
_candles: dict[tuple, tuple[float, Any]] = {}
_lock = threading.Lock()  # one forecast at a time from a single-ticker request
_model_slots = threading.Semaphore(SCAN_WORKERS)  # caps concurrent model calls
_model_lock = threading.Lock()  # Kronos predictor is not thread-safe: serialize inference
_watchlist_lock = threading.Lock()
_watchlist_cache: dict[str, str] | None = None


def save_watchlist(items: dict[str, str]) -> None:
    WATCHLIST_PATH.parent.mkdir(parents=True, exist_ok=True)
    WATCHLIST_PATH.write_text(json.dumps(items, indent=2))


def watchlist() -> dict[str, str]:
    """The tickers the user keeps, seeded from DEFAULT_WATCHLIST on first run."""
    global _watchlist_cache
    if _watchlist_cache is not None:
        return _watchlist_cache
    try:
        data = json.loads(WATCHLIST_PATH.read_text())
    except Exception:
        data = None
    if not data:
        data = dict(DEFAULT_WATCHLIST)
        save_watchlist(data)
    _watchlist_cache = {str(k).upper(): str(v) for k, v in data.items()}
    return _watchlist_cache


def set_watchlist(items: dict[str, str]) -> None:
    global _watchlist_cache
    save_watchlist(items)
    _watchlist_cache = items


def get_predictor(name: str):
    if name not in _predictors:
        if LITE_ENGINE:
            _predictors[name] = LitePredictor(max_context=MODELS[name][2], threads=MODEL_THREADS)
        else:
            model_id, tok_id, max_ctx = MODELS[name]
            tokenizer = KronosTokenizer.from_pretrained(tok_id)
            model = Kronos.from_pretrained(model_id)
            _predictors[name] = KronosPredictor(model, tokenizer, device=DEVICE, max_context=max_ctx)
    return _predictors[name]


# ---------------------------------------------------------------- market data


def _throttle() -> None:
    """Keep at least 0.7s between Yahoo calls so a scan of 6 names is not rate limited."""
    global _last_call
    with _max_concurrency:
        wait = 0.7 - (_time.time() - _last_call)
        if wait > 0:
            _time.sleep(wait)
        _last_call = _time.time()


def fetch_candles(symbol: str, interval: str, limit: int,
                  span: str | None = None) -> pd.DataFrame:
    """Closed candles for a ticker from Yahoo Finance (no API key needed)."""
    last_err: Exception | None = None
    payload = None
    params = {"interval": interval, "range": span or RANGES[interval], "includePrePost": "false"}
    for attempt in range(3):
        for host in YAHOO_HOSTS:
            try:
                _throttle()
                r = requests.get(
                    f"{host}/v8/finance/chart/{urlquote(symbol, safe='')}",
                    params=params,
                    headers=HEADERS,
                    timeout=20,
                )
                r.raise_for_status()
                payload = r.json()["chart"]["result"][0]
                break
            except Exception as exc:  # try the next host, then back off
                last_err = exc
        if payload is not None:
            break
        _time.sleep(1.5 * (attempt + 1))
    if payload is None:
        raise HTTPException(502, f"Could not reach Yahoo Finance for {symbol}: {last_err}")

    ts = payload.get("timestamp") or []
    quote = (payload.get("indicators", {}).get("quote") or [{}])[0]
    df = pd.DataFrame(
        {
            "open_ms": np.asarray(ts, dtype="int64") * 1000,
            "open": quote.get("open"),
            "high": quote.get("high"),
            "low": quote.get("low"),
            "close": quote.get("close"),
            "volume": quote.get("volume"),
        }
    )
    df = df.dropna(subset=["open", "high", "low", "close"])
    if df.empty:
        raise HTTPException(502, f"Yahoo returned no usable candles for {symbol}.")
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    df["volume"] = df["volume"].fillna(0.0)
    df["amount"] = df["close"] * df["volume"]

    # drop the candle that is still forming
    now_ms = int(_time.time() * 1000)
    df = df[df["open_ms"] + INTERVAL_MS[interval] <= now_ms]
    df = df.tail(limit).reset_index(drop=True)
    if len(df) < 30:
        raise HTTPException(502, f"Not enough closed candles for {symbol}.")
    return df


def lookup_symbol(symbol: str) -> dict:
    """Validate a ticker against Yahoo and read its display name."""
    symbol = symbol.strip().upper()
    if not symbol or len(symbol) > 12:
        raise HTTPException(400, "Enter a ticker like AAPL, BA or BTC-USD.")
    for host in YAHOO_HOSTS:
        try:
            _throttle()
            r = requests.get(
                f"{host}/v8/finance/chart/{urlquote(symbol, safe='')}",
                params={"interval": "1d", "range": "5d", "includePrePost": "false"},
                headers=HEADERS,
                timeout=20,
            )
            r.raise_for_status()
            result = r.json().get("chart", {}).get("result") or []
            if not result:
                continue
            meta = result[0].get("meta", {})
            name = meta.get("longName") or meta.get("shortName") or meta.get("symbol") or symbol
            return {"symbol": meta.get("symbol") or symbol, "name": str(name)[:60]}
        except Exception:
            continue
    raise HTTPException(404, f"No market data for {symbol}. Check the ticker and try again.")


# ---------------------------------------------------------------- forecasting


def statistical_paths(df: pd.DataFrame, samples: int) -> np.ndarray:
    """Fallback forecaster: simulated random walks from recent log returns."""
    close = df["close"].to_numpy(dtype=float)
    window = close[-121:]
    rets = np.diff(np.log(window))
    recent = rets[-60:] if len(rets) >= 60 else rets
    mu, sigma = float(np.mean(recent)), float(np.std(recent) + 1e-9)
    rng = np.random.default_rng(11)
    paths = []
    for _ in range(max(samples, 40)):  # simulation is free; more paths = steadier odds
        steps = rng.normal(mu, sigma, PRED_LEN)
        closes = close[-1] * np.exp(np.cumsum(steps))
        opens = np.concatenate([[close[-1]], closes[:-1]])
        highs = np.maximum(opens, closes) * (1 + sigma * 0.55)
        lows = np.minimum(opens, closes) * (1 - sigma * 0.55)
        paths.append(np.column_stack([opens, highs, lows, closes]))
    return np.stack(paths)


def fetch_candles_cached(symbol: str, interval: str, limit: int) -> pd.DataFrame:
    """Candles with a short cache, so a repeat scan needs no network at all."""
    key = (symbol, interval, limit)
    now = _time.time()
    if CANDLE_TTL_SEC > 0:
        hit = _candles.get(key)
        if hit and now - hit[0] < CANDLE_TTL_SEC:
            return hit[1]
    df = fetch_candles(symbol, interval, limit)
    if len(_candles) > 200:  # keep the memo small
        _candles.clear()
    _candles[key] = (now, df)
    return df


def run_forecast(symbol: str, interval: str, model_name: str, samples: int,
                 frame: pd.DataFrame | None = None) -> dict:
    max_ctx = MODELS[model_name][2]
    df = frame if frame is not None else fetch_candles_cached(symbol, interval, min(max_ctx, LOOKBACK))
    last_ms = int(df["open_ms"].iloc[-1])
    cache_key = (symbol, interval, model_name, samples, last_ms)
    cached = _cache.get(cache_key)
    if cached is not None:
        return cached
    with _model_slots:  # same sample paths, just several tickers at once
        result = forecast_frame(df, symbol, interval, model_name, samples)
    if len(_cache) > 500:
        _cache.clear()
    _cache[cache_key] = result
    return result


def forecast_frame(df: pd.DataFrame, symbol: str, interval: str, model_name: str,
                   samples: int) -> dict:
    """Forecast from an explicit candle frame — used live and by the backtest."""
    step = INTERVAL_MS[interval]
    last_ms = int(df["open_ms"].iloc[-1])
    engine = f"Kronos-{model_name}"
    if KRONOS_OK:
        try:
            with _model_lock:
                predictor = get_predictor(model_name)
                x_ts = pd.Series(pd.to_datetime(df["open_ms"], unit="ms"))
                future_ms = [last_ms + step * (i + 1) for i in range(PRED_LEN)]
                y_ts = pd.Series(pd.to_datetime(future_ms, unit="ms"))
                if getattr(predictor, "supports_paths", False):
                    # Batched paths: same maths, far less overhead. On the small host the
                    # batch is the memory peak, so 8 paths run as two passes of 4 here
                    # (a single pass of 8 was killed by the 512 MB limit).
                    cap = LITE_BATCH if LITE_ENGINE else samples
                    chunks = [min(cap, samples - i) for i in range(0, samples, cap)] or [1]
                    parts = []
                    for n in chunks:
                        paths = predictor.predict(
                            df=df[COLS],
                            x_timestamp=x_ts,
                            y_timestamp=y_ts,
                            pred_len=PRED_LEN,
                            T=1.0,
                            top_p=0.9,
                            sample_count=n,
                            return_paths=True,
                        )
                        parts.append(np.asarray(paths)[:, :, :4])
                    stack = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
                else:
                    runs = []
                    for _ in range(samples):
                        pred = predictor.predict(
                            df=df[COLS],
                            x_timestamp=x_ts,
                            y_timestamp=y_ts,
                            pred_len=PRED_LEN,
                            T=1.0,
                            top_p=0.9,
                            sample_count=1,
                            verbose=False,
                        )
                        runs.append(pred[["open", "high", "low", "close"]].to_numpy(dtype=float))
                    stack = np.stack(runs)
        except Exception:  # model weights missing / OOM: still give an answer
            stack = statistical_paths(df, samples)
            engine = "statistical (Kronos failed)"
    else:
        stack = statistical_paths(df, samples)
        engine = "statistical"

    future_ms = [last_ms + step * (i + 1) for i in range(PRED_LEN)]
    mean = stack.mean(axis=0)
    closes = stack[:, :, 3]
    lo_q, hi_q = (10, 90) if len(closes) >= 3 else (0, 100)
    lo = np.percentile(closes, lo_q, axis=0)
    hi = np.percentile(closes, hi_q, axis=0)
    last_close = float(df["close"].iloc[-1])

    shown = df.tail(HISTORY_SHOWN)
    result = {
        "symbol": symbol,
        "name": watchlist().get(symbol, symbol),
        "interval": interval,
        "model": model_name,
        "engine": engine,
        "device": DEVICE,
        "samples": len(closes),
        "last_close": last_close,
        "prob_up": float(np.mean(closes[:, -1] > last_close)),
        "history": [
            {
                "time": int(r.open_ms // 1000),
                "open": float(r.open),
                "high": float(r.high),
                "low": float(r.low),
                "close": float(r.close),
            }
            for r in shown.itertuples()
        ],
        "forecast": [
            {
                "time": future_ms[i] // 1000,
                "open": float(mean[i, 0]),
                "high": float(mean[i, 1]),
                "low": float(mean[i, 2]),
                "close": float(mean[i, 3]),
            }
            for i in range(PRED_LEN)
        ],
        "band": [
            {"time": future_ms[i] // 1000, "lo": float(lo[i]), "hi": float(hi[i])}
            for i in range(PRED_LEN)
        ],
        "change_pct": (last_close / float(df["close"].iloc[-2]) - 1) * 100 if len(df) > 1 else 0.0,
        "atr_pct": atr_pct(df),
        "trend": trend_label(df),
    }
    return result


def atr_pct(df: pd.DataFrame, n: int = 14) -> float:
    close, high, low = df["close"], df["high"], df["low"]
    prev = close.shift(1)
    tr = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    atr = float(tr.rolling(n).mean().iloc[-1])
    last = float(close.iloc[-1])
    return atr / last * 100 if last else 0.0


def trend_label(df: pd.DataFrame) -> str:
    close = df["close"]
    fast = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
    slow = float(close.ewm(span=50, adjust=False).mean().iloc[-1])
    if fast > slow * 1.002:
        return "up"
    if fast < slow * 0.998:
        return "down"
    return "sideways"


# ---------------------------------------------------------------- signal engine


def _strike_step(price: float) -> float:
    for cap, step in ((25, 1.0), (100, 2.5), (250, 5.0), (500, 10.0)):
        if price < cap:
            return step
    return 25.0


def _nearest_strike(price: float, step: float) -> float:
    """Closest listed strike — at-the-money, not deep in or out of it."""
    return round(price / step) * step


def _next_friday(day: date) -> date:
    ahead = (4 - day.weekday()) % 7
    return day + timedelta(days=ahead)


# Extra days added past the forecast horizon when choosing the expiry.
# "nearest" is the closest Friday; the others push the contract out so theta is gentler.
EXPIRY_OPTIONS = {"nearest": 0, "2w": 14, "1m": 30, "3m": 90}
DEFAULT_EXPIRY = "nearest"
SETTINGS_PATH = alerts.STATE_DIR / "settings.json"
_settings_cache: dict[str, str] | None = None


def load_settings() -> dict[str, str]:
    global _settings_cache
    if _settings_cache is not None:
        return _settings_cache
    try:
        data = json.loads(SETTINGS_PATH.read_text())
    except Exception:
        data = {}
    expiry = data.get("expiry") if data.get("expiry") in EXPIRY_OPTIONS else DEFAULT_EXPIRY
    _settings_cache = {"expiry": expiry}
    return _settings_cache


def save_settings(expiry: str) -> dict[str, str]:
    global _settings_cache
    SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS_PATH.write_text(json.dumps({"expiry": expiry}, indent=2))
    _settings_cache = {"expiry": expiry}
    return _settings_cache


def pick_expiry(interval: str, now: datetime | None = None) -> date:
    """Suggested expiry: past the forecast horizon plus the chosen offset, on a Friday."""
    anchor = now or datetime.now(timezone.utc)
    horizon_end = anchor + timedelta(minutes=PRED_LEN * INTERVAL_MS[interval] // 60_000)
    extra = EXPIRY_OPTIONS[load_settings()["expiry"]]
    return _next_friday((horizon_end + timedelta(days=1 + extra)).date())


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def option_greeks(spot: float, strike: float, years: float, rate: float,
                  vol: float, kind: str) -> tuple[float, float]:
    """Delta per share and theta per share per calendar day (negative for longs)."""
    if years <= 0 or vol <= 0 or spot <= 0 or strike <= 0:
        itm = spot > strike
        delta = (1.0 if itm else 0.0) if kind == "C" else (-1.0 if not itm else 0.0)
        return delta, 0.0
    sqrt_t = math.sqrt(years)
    d1 = (math.log(spot / strike) + (rate + 0.5 * vol * vol) * years) / (vol * sqrt_t)
    d2 = d1 - vol * sqrt_t
    # time decay of the extrinsic value, shared by calls and puts
    carry = spot * _norm_pdf(d1) * vol / (2.0 * sqrt_t)
    discount = rate * strike * math.exp(-rate * years)
    if kind == "C":
        delta = _norm_cdf(d1)
        theta_year = -carry - discount * _norm_cdf(d2)
    else:
        delta = _norm_cdf(d1) - 1.0
        theta_year = -carry + discount * _norm_cdf(-d2)
    return delta, theta_year / 365.0


def black_scholes(spot: float, strike: float, years: float, rate: float,
                  vol: float, kind: str) -> float:
    """European call/put price per share. `kind` is "C" or "P"."""
    if years <= 0 or vol <= 0 or spot <= 0 or strike <= 0:
        return max(spot - strike, 0.0) if kind == "C" else max(strike - spot, 0.0)
    sqrt_t = math.sqrt(years)
    d1 = (math.log(spot / strike) + (rate + 0.5 * vol * vol) * years) / (vol * sqrt_t)
    d2 = d1 - vol * sqrt_t
    if kind == "C":
        return spot * _norm_cdf(d1) - strike * math.exp(-rate * years) * _norm_cdf(d2)
    return strike * math.exp(-rate * years) * _norm_cdf(-d2) - spot * _norm_cdf(-d1)


SESSION_MINUTES = 390          # a 6.5 hour US trading session
TRADING_DAYS_PER_YEAR = 252


def _horizon_years(interval: str) -> float:
    """Forecast horizon in trading years — stocks do not move overnight."""
    if interval == "1d":
        days = PRED_LEN
    else:
        days = PRED_LEN * (INTERVAL_MS[interval] / 60_000) / SESSION_MINUTES
    return max(days / TRADING_DAYS_PER_YEAR, 1e-6)


def implied_vol(fc: dict, interval: str) -> float:
    """Annualised volatility from the model's own forecast spread (ATR fallback)."""
    band = fc["band"][-1]
    sigma_h = 0.0
    if band["lo"] > 0 and band["hi"] > band["lo"]:
        # the 10th-90th percentile spans about +/-1.2816 sigma of the log move
        sigma_h = math.log(band["hi"] / band["lo"]) / (2 * 1.2816)
    vol = sigma_h / math.sqrt(_horizon_years(interval)) if sigma_h > 0 else 0.0
    # candle-range estimate, also on a trading-session clock
    candles_per_year = TRADING_DAYS_PER_YEAR * SESSION_MINUTES / (INTERVAL_MS[interval] / 60_000)
    vol_atr = (fc["atr_pct"] / 100) * math.sqrt(candles_per_year)
    vol = max(vol, vol_atr) if vol > 0 else vol_atr
    return min(max(vol, 0.15), 1.50)


def estimate_option(spot: float, strike: float, expiry: date, interval: str,
                    fc: dict, action: str) -> dict:
    """Rough premium and cost per contract for the suggested strike and expiry."""
    days = max((expiry - datetime.now(timezone.utc).date()).days, 1)
    years = days / 365
    vol = implied_vol(fc, interval)
    kind = "C" if action == "CALL" else "P"
    mid = max(black_scholes(spot, strike, years, RISK_FREE_RATE, vol, kind), 0.01)
    low = max(black_scholes(spot, strike, years, RISK_FREE_RATE, vol * 0.85, kind), 0.01)
    high = max(black_scholes(spot, strike, years, RISK_FREE_RATE, vol * 1.15, kind), 0.01)
    breakeven = strike + mid if kind == "C" else strike - mid
    delta, theta = option_greeks(spot, strike, years, RISK_FREE_RATE, vol, kind)
    return {
        # how the premium moves per $1 of stock, and per calendar day of waiting
        "delta": round(delta, 3),
        "delta_shares": round(delta * 100, 1),
        "theta": round(theta, 3),
        "theta_contract": round(theta * 100, 2),
        "premium": round(mid, 2),
        "premium_low": round(low, 2),
        "premium_high": round(high, 2),
        # one standard US option contract covers 100 shares
        "contract_cost": round(mid * 100, 2),
        "contract_cost_low": round(low * 100, 2),
        "contract_cost_high": round(high * 100, 2),
        "breakeven": round(breakeven, 2),
        "iv_pct": round(vol * 100),
        "days": days,
    }


def _entry_expiry(entry_ms: int, interval: str) -> datetime:
    """The expiry a live signal would have used, anchored to the trade's own date."""
    entry_dt = datetime.fromtimestamp(entry_ms / 1000, tz=timezone.utc)
    expiry = pick_expiry(interval, entry_dt)
    # options trade until the close, so treat expiry as the end of that day
    return datetime(expiry.year, expiry.month, expiry.day, 20, 0, tzinfo=timezone.utc)


def _option_value(spot: float, strike: float, expiry_dt: datetime, at_ms: int,
                  vol: float, kind: str) -> float:
    """Per-share option value at a moment in time, holding implied vol constant."""
    at_dt = datetime.fromtimestamp(at_ms / 1000, tz=timezone.utc)
    years = max((expiry_dt - at_dt).total_seconds(), 0.0) / (365 * 86400)
    return black_scholes(spot, strike, years, RISK_FREE_RATE, vol, kind)


def _human_period(minutes: int) -> str:
    if minutes < 90:
        return f"{max(minutes, 5)} minutes"
    if minutes < 60 * 24:
        return f"{round(minutes / 60)} hours"
    days = round(minutes / (60 * 24))
    return f"{days} day" if days == 1 else f"{days} days"


# A CALL or PUT is only called when every gate below passes.
# Live signals always use DEFAULT_GATES. A backtest may pass its own copy of these
# so looser or tighter entries can be measured without changing what the app alerts on.
DEFAULT_GATES: dict[str, Any] = {
    "min_confidence": 70.0,  # blended agreement + expected-move score (0-100)
    "min_agreement": 0.70,   # share of simulated paths finishing in the same direction
    "min_move_pct": 0.50,    # expected % move across the whole forecast horizon
    "min_abs_move": 0.0,     # ignore forecasts smaller than this in either direction
    "min_edge": 0.35,        # expected move divided by a normal horizon-sized move
    "min_rr": 1.30,          # reward-to-risk at the 1.5x ATR stop
    "require_trend": True,   # only take trades in the direction of the 20/50 EMA trend
}

# What live alerts use, per timeframe. Intraday forecasts fired far too rarely at the
# strict defaults on a full watchlist, so they run a looser entry; daily candles keep
# the trend filter because their raw direction is the weaker part.
GATE_PROFILES: dict[str, dict] = {
    "strict": {},
    "intraday": {
        "min_confidence": 66.0,
        "min_agreement": 0.60,
        "min_move_pct": 0.20,
        # Measured over 240 hourly windows: forecasts that saw less than a 1% move
        # were no better than a coin toss, so they are ignored (53% vs 48% direction).
        "min_abs_move": 1.0,
        "min_edge": 0.12,
        "require_trend": False,
    },
    "daily": {
        "min_confidence": 64.0,
        "min_agreement": 0.55,
        "min_move_pct": 0.15,
        "min_abs_move": 1.0,
        "min_edge": 0.10,
        "require_trend": True,
    },
}


def live_gates(interval: str) -> dict:
    return GATE_PROFILES["daily" if interval == "1d" else "intraday"]


# How a called trade is meant to be exited, per timeframe. On the same 112 daily
# windows (scripts/exit_rules.py) holding to the end of the 24-candle horizon was
# the only rule with a P&L confidence interval clear of zero; the 1.5x ATR stop /
# 2x ATR target gave back most of the move, and a trailing stop lost money. Daily
# therefore runs without a bracket; intraday keeps it, where it was least bad.
EXIT_RULES: dict[str, str] = {"daily": "hold", "intraday": "bracket"}


def exit_rule(interval: str) -> str:
    return EXIT_RULES["daily" if interval == "1d" else "intraday"]


_GATE_BOUNDS = {
    "min_confidence": (0.0, 100.0),
    "min_agreement": (0.0, 1.0),
    "min_move_pct": (0.0, 50.0),
    "min_abs_move": (0.0, 50.0),
    "min_edge": (0.0, 10.0),
    "min_rr": (0.0, 20.0),
}


def clean_gates(gates: dict | None, interval: str | None = None) -> dict:
    """Merge a request's gate overrides onto the timeframe's live gates.

    A backtest with no overrides must measure the entries the app actually alerts
    on, not the stricter defaults; otherwise its trade count understates the app.
    """
    out = dict(DEFAULT_GATES)
    if interval is not None:
        out.update(live_gates(interval))
    for key, value in (gates or {}).items():
        if value is None:
            continue
        if key == "require_trend":
            out[key] = bool(value)
            continue
        if key not in _GATE_BOUNDS:
            raise HTTPException(400, f"Unknown gate '{key}'.")
        lo, hi = _GATE_BOUNDS[key]
        val = float(value)
        if not lo <= val <= hi:
            raise HTTPException(400, f"{key} must be between {lo:g} and {hi:g}.")
        out[key] = val
    return out

# Used only to price the suggested contract (premium estimate), never for signals.
RISK_FREE_RATE = float(os.environ.get("RISK_FREE_RATE", "0.045"))


def build_signal(symbol: str, interval: str, model_name: str, samples: int,
                 frame: pd.DataFrame | None = None) -> dict:
    return build_signal_from(run_forecast(symbol, interval, model_name, samples, frame))


def build_signal_from(fc: dict, gates: dict | None = None,
                      rule: str | None = None) -> dict:
    # Live signals use the timeframe's profile; a backtest can override any gate,
    # and may also swap the exit rule (hold vs bracket) to compare the two.
    g = {**DEFAULT_GATES, **live_gates(fc["interval"]), **(gates or {})}
    symbol = fc["symbol"]
    interval = fc["interval"]
    last = fc["last_close"]
    end = fc["forecast"][-1]
    band = fc["band"][-1]
    prob_up = fc["prob_up"]
    exp_ret = (end["close"] / last - 1) * 100
    atr = fc["atr_pct"]
    noise = max(atr * math.sqrt(PRED_LEN), 0.05)
    edge = exp_ret / noise  # signal-to-noise in horizon-sized moves
    trend = fc["trend"]

    bull = 100 * (0.7 * prob_up + 0.3 * (1 / (1 + math.exp(-edge * 1.8))))
    bear = 100 - bull

    # Which way the blended score leans, if it leans strongly enough to matter.
    if bull >= g["min_confidence"]:
        side = "CALL"
    elif bear >= g["min_confidence"]:
        side = "PUT"
    else:
        side = None

    want = "down" if side == "PUT" else "up"
    # A forecast too small to trade is ignored whichever way it leans.
    size_ok = abs(exp_ret) >= g["min_abs_move"]
    if side == "PUT":
        confidence, agreement = bear, 1 - prob_up
        move_ok, edge_ok, trend_ok = (
            exp_ret <= -g["min_move_pct"],
            edge <= -g["min_edge"],
            (trend == want) if g["require_trend"] else True,
        )
    else:
        confidence, agreement = bull, prob_up
        move_ok, edge_ok, trend_ok = (
            exp_ret >= g["min_move_pct"],
            edge >= g["min_edge"],
            (trend == want) if g["require_trend"] else True,
        )

    # How many of the simulated paths finished on the called side. This is what the
    # app shows; it is a count of agreeing paths, not a probability of being right.
    paths_total = int(fc.get("samples") or 0)
    paths_agree = int(round(agreement * paths_total)) if paths_total else 0

    rule = rule or exit_rule(interval)
    atr_abs = atr / 100 * last
    entry = last
    if rule in ("hold", "trail"):
        # Hold: leave the trade alone until the forecast window ends.
        # Trail: no fixed target either; the stop follows the best price 1.5 ATR behind.
        stop = None
        target = end["close"] if rule == "hold" else None
        rr = None
    elif side == "CALL":
        stop = last - 1.5 * atr_abs
        target = max(end["close"], last + 2.0 * atr_abs)
    elif side == "PUT":
        stop = last + 1.5 * atr_abs
        target = min(end["close"], last - 2.0 * atr_abs)
    else:
        stop, target = last - 1.5 * atr_abs, last + 2.0 * atr_abs

    risk = abs(entry - stop) if stop is not None else 0.0
    rr = abs(target - entry) / risk if risk else None

    checks = [
        {"label": "Setup score", "value": f"{confidence:.0f} / 100", "need": f"{g['min_confidence']:g}+",
         "pass": confidence >= g["min_confidence"]},
        {"label": "Paths agreeing", "value": f"{paths_agree} of {paths_total}",
         "need": f"{g['min_agreement'] * paths_total:.0f}+", "pass": agreement >= g["min_agreement"]},
        {"label": "Expected move", "value": f"{exp_ret:+.2f}%", "need": f"{g['min_move_pct']:.1f}%+",
         "pass": move_ok},
        {"label": "Forecast size", "value": f"{abs(exp_ret):.2f}%",
         "need": f"{g['min_abs_move']:.1f}%+", "pass": size_ok},
        {"label": "Edge vs noise", "value": f"{edge:+.2f}×", "need": f"{g['min_edge']:.2f}×+",
         "pass": edge_ok},
        {"label": "Trend", "value": trend, "need": "down" if side == "PUT" else "up",
         "pass": trend_ok},
    ]
    if rule in ("hold", "trail"):
        # Nothing to reward/risk against a fixed target: hold runs to the horizon,
        # and a trailing stop has no target at all.
        label = "hold to horizon" if rule == "hold" else "trail 1.5x ATR"
        checks.append({"label": "Exit rule", "value": label, "need": "no target",
                       "pass": True})
    else:
        checks.append({"label": "Reward / risk", "value": f"{rr:.1f}×", "need": f"{g['min_rr']:.1f}×+",
                       "pass": rr >= g["min_rr"]})
    action = side if (side is not None and all(c["pass"] for c in checks)) else "WAIT"

    minutes = PRED_LEN * INTERVAL_MS[interval] // 60_000
    now = datetime.now(timezone.utc)
    horizon_end = now + timedelta(minutes=minutes)
    expiry = pick_expiry(interval, now)
    option = None
    if action == "WAIT":
        strike = None
        contract = "No contract — no setup strong enough"
        failing = [c for c in checks if not c["pass"]][:2]
        missing = ", ".join(f"{c['label'].lower()} {c['value']} (needs {c['need']})" for c in failing)
        plan = f"No trade — not strong enough: {missing}."
    else:
        strike = _nearest_strike(entry, _strike_step(last))
        contract = f"{symbol} {strike:g} {'C' if action == 'CALL' else 'P'} · exp {expiry.strftime('%d %b')}"
        plan = f"Buy a {action} when {symbol} is near {entry:,.2f}."
        if rule == "hold":
            plan += (f" Hold to the end of the horizon (about {_human_period(minutes)}); "
                     "no stop and no target.")
        elif rule == "trail":
            plan += (" Trail a stop 1.5x the average candle range behind the best price; "
                     "no target.")
        option = estimate_option(last, strike, expiry, interval, fc, action)

    rationale = [
        f"Model sees {exp_ret:+.2f}% over the next {PRED_LEN} {INTERVAL_LABEL[interval]} candles "
        f"(close {end['close']:,.2f}).",
        f"{paths_agree} of {paths_total} simulated paths finished on the called side "
        f"({agreement * 100:.0f}% of the paths, {paths_total - paths_agree} against).",
        f"Trend is {trend}; volatility is {atr:.2f}% per candle.",
        f"Likely final close lands between {band['lo']:,.2f} and {band['hi']:,.2f}.",
    ]
    if rule == "hold":
        rationale.append(
            "Exit: hold to the end of the horizon, no stop or target — on daily history "
            "that was the only exit rule that made money."
        )
    elif rule == "trail":
        rationale.append(
            "Exit: 1.5x ATR trailing stop, no target, so a winner is given room but "
            "a reversal gives the gain back to that stop."
        )

    return {
        "symbol": symbol,
        "name": fc["name"],
        "price": last,
        "change_pct": fc["change_pct"],
        "action": action,
        "confidence": round(confidence) if action != "WAIT" else round(max(bull, bear)),
        "paths_agree": paths_agree,
        "paths_total": paths_total,
        "checks": checks,
        "entry": entry,
        "target": target,
        "stop": stop,
        "rr": rr,
        "exit_rule": rule,
        "strike": strike,
        "expiry": expiry.isoformat(),
        "expiry_label": expiry.strftime("%a %d %b %Y"),
        "contract": contract,
        "hold": _human_period(minutes),
        "entry_time": now.isoformat(timespec="minutes"),
        "exit_time": horizon_end.isoformat(timespec="minutes"),
        "horizon_label": f"next {PRED_LEN} {INTERVAL_LABEL[interval]} candles",
        "prob_up": prob_up,
        "expected_change_pct": exp_ret,
        "band_lo": band["lo"],
        "band_hi": band["hi"],
        "atr_pct": atr,
        "trend": trend,
        "engine": fc["engine"],
        "plan": plan,
        "rationale": rationale,
        "option": option,
    }


# ---------------------------------------------------------------- backtest

_backtests: dict[str, dict] = {}
_backtest_lock = threading.Lock()
MAX_BACKTEST_JOBS = 12

_scans: dict[str, dict] = {}
_scan_lock = threading.Lock()
MAX_SCAN_JOBS = 6
_current_scan: dict[str, str | None] = {"id": None}


def simulate_backtest(symbol: str, interval: str, model_name: str, samples: int,
                      checkpoints: int, on_step=None, gates: dict | None = None,
                      rule: str | None = None, risk_usd: float = 500.0) -> dict:
    """Replay history: what would the app have called, and was it right?

    Each window ends where the forecast window before it stopped, so the windows are
    non-overlapping. Stops are checked before targets inside the same candle
    (conservative), and the direction is scored on the real close PRED_LEN candles later.
    """
    # Intraday history can go deeper than one forecast window; daily is capped by
    # how much history Yahoo serves. Either way each forecast is fed LOOKBACK bars.
    context = min(MODELS[model_name][2], LOOKBACK)
    # Reach back as far as the backtest window budget allows (each forecast still
    # only sees `context` candles), fetching a longer Yahoo range when needed.
    history = max(context, BACKTEST_BARS)
    df = fetch_candles(symbol, interval, min(history, context * 4),
                       span=BACKTEST_RANGE.get(interval))
    min_history = 120
    usable = max(1, (len(df) - min_history) // PRED_LEN - 1)
    windows = max(1, min(checkpoints, usable))
    trades: list[dict] = []
    engine = None

    for k in range(windows):
        end = len(df) - PRED_LEN * (windows - k)
        # Feed the model only its live context window, never the whole 10-year
        # history: a 2,000-candle input overruns the free host's memory.
        known = df.iloc[:end].tail(context).reset_index(drop=True)
        future = df.iloc[end:end + PRED_LEN].reset_index(drop=True)
        if len(known) < min_history or len(future) < PRED_LEN:
            continue
        try:
            fc = forecast_frame(known, symbol, interval, model_name, samples)
            # "both" scores the same signal with each exit rule, so the two P&Ls are
            # paired trade-for-trade (samples are drawn fresh on every run).
            signal = build_signal_from(fc, gates, "hold" if rule == "both" else rule)
        except Exception:  # a window that fails simply is not scored
            continue
        engine = fc["engine"]
        entry = float(known["close"].iloc[-1])
        actual_move = (float(future["close"].iloc[-1]) / entry - 1) * 100
        row = {
            "at": int(known["open_ms"].iloc[-1] // 1000),
            "action": signal["action"],
            "confidence": signal["confidence"],
            "entry": round(entry, 4),
            "target": round(signal["target"], 4) if signal["target"] is not None else None,
            "stop": round(signal["stop"], 4) if signal["stop"] is not None else None,
            "predicted_move": round(signal["expected_change_pct"], 2),
            "actual_move": round(actual_move, 2),
            "outcome": "no trade",
            "correct": None,
            # Did the raw forecast point the right way, gates aside?
            "lean_right": (signal["expected_change_pct"] > 0) == (actual_move > 0),
        }
        if signal["action"] in ("CALL", "PUT"):
            side = signal["action"]
            row["correct"] = actual_move > 0 if side == "CALL" else actual_move < 0

            # Cash result of the suggested contract, priced with the same
            # Black-Scholes estimate the app shows live (one contract = 100 shares).
            entry_ms = int(known["open_ms"].iloc[-1]) + INTERVAL_MS[interval]
            strike = _nearest_strike(entry, _strike_step(entry))
            vol = implied_vol(fc, interval)
            expiry_dt = _entry_expiry(entry_ms, interval)
            kind = "C" if side == "CALL" else "P"
            entry_premium = max(_option_value(entry, strike, expiry_dt, entry_ms, vol, kind), 0.01)
            # Greeks of the contract as it was entered, so a row can show what the
            # exposure and the daily time cost looked like when the trade was taken.
            years = max((expiry_dt - datetime.fromtimestamp(entry_ms / 1000, tz=timezone.utc)).total_seconds(), 0.0) / (365 * 86400)
            g_delta, g_theta = option_greeks(entry, strike, years, RISK_FREE_RATE, vol, kind)

            atr_abs = entry * float(fc["atr_pct"]) / 100
            end_close = float(fc["forecast"][-1]["close"])
            bars = [(int(b["open_ms"]), float(b["high"]), float(b["low"]))
                    for _, b in future.iterrows()]
            horizon_spot = float(future["close"].iloc[-1])
            horizon_ms = bars[-1][0] + INTERVAL_MS[interval]

            def walk(stop: float | None, target: float | None):
                """First stop or target inside the window, else the horizon close.

                Inside one candle the stop is checked first, which is the
                conservative order when a bar covers both levels.
                """
                spot, when, outcome = horizon_spot, horizon_ms, "expired"
                for ms, hi, lo in bars:
                    hit = None
                    if side == "CALL":
                        if stop is not None and lo <= stop:
                            hit = "stop"
                        elif target is not None and hi >= target:
                            hit = "target"
                    else:
                        if stop is not None and hi >= stop:
                            hit = "stop"
                        elif target is not None and lo <= target:
                            hit = "target"
                    if hit:
                        spot = stop if hit == "stop" else target
                        when, outcome = ms + INTERVAL_MS[interval], hit
                        break
                return float(spot), when, outcome

            # Three exits, all scored on this one signal:
            #   hold    - untouched to the 24-candle horizon, no stop, no target
            #   bracket - the live intraday rule: 1.5x ATR stop, 2x ATR target
            #   trail   - same opening stop, then it only follows the best price
            if side == "CALL":
                b_stop = entry - 1.5 * atr_abs
                b_target = max(end_close, entry + 2.0 * atr_abs)
            else:
                b_stop = entry + 1.5 * atr_abs
                b_target = min(end_close, entry - 2.0 * atr_abs)

            hold_exit = (horizon_spot, horizon_ms, "horizon")
            bracket_exit = walk(b_stop, b_target)

            trail = b_stop
            tr_spot, tr_ms, tr_out = horizon_spot, horizon_ms, "expired"
            for ms, hi, lo in bars:
                if side == "CALL":
                    if lo <= trail:
                        tr_spot, tr_ms, tr_out = trail, ms + INTERVAL_MS[interval], "trail"
                        break
                    trail = max(trail, hi - 1.5 * atr_abs)
                else:
                    if hi >= trail:
                        tr_spot, tr_ms, tr_out = trail, ms + INTERVAL_MS[interval], "trail"
                        break
                    trail = min(trail, lo + 1.5 * atr_abs)
            trail_exit = (tr_spot, tr_ms, tr_out)

            def premium_at(spot: float, when: int) -> float:
                return max(_option_value(spot, strike, expiry_dt, when, vol, kind), 0.0)

            # Risk per contract: what a stop-out costs on the bracket and the trail,
            # and the whole premium on a hold (no stop, so the premium is the max loss).
            # Price the stop at the candle that first reaches it, since the option
            # keeps losing time value until then.
            stop_when = horizon_ms
            for ms, hi, lo in bars:
                if (side == "CALL" and lo <= b_stop) or (side == "PUT" and hi >= b_stop):
                    stop_when = ms + INTERVAL_MS[interval]
                    break
            stop_premium = premium_at(b_stop, stop_when)
            risk_bracket = max((entry_premium - stop_premium) * 100, 1.0)
            risk_hold = max(entry_premium * 100, 1.0)

            exits: dict[str, dict] = {}
            for label, (spot, when, outcome), risk_per in (
                ("hold", hold_exit, risk_hold),
                ("bracket", bracket_exit, risk_bracket),
                ("trail", trail_exit, risk_bracket),
            ):
                exit_premium = premium_at(spot, when)
                pnl = round((exit_premium - entry_premium) * 100, 2)
                contracts = risk_usd / risk_per
                exits[label] = {
                    "outcome": outcome,
                    "exit": round(spot, 4),
                    "exit_ms": int(when),
                    "exit_premium": round(exit_premium, 2),
                    "pnl": pnl,
                    "return_pct": round((exit_premium / entry_premium - 1) * 100, 1),
                    "contracts": round(contracts, 3),
                    # Fractional contracts, sized so a stop-out loses about risk_usd.
                    "risk_pnl": round(pnl * contracts, 2),
                }

            # The headline numbers follow whichever exit was asked for; when the
            # report compares exits, hold is the headline and the others ride along.
            base_label = exit_rule(interval) if rule in (None, "both", "all") else rule
            base = exits[base_label]
            row.update({
                "outcome": base["outcome"],
                "delta": round(g_delta, 3),
                "theta_contract": round(g_theta * 100, 2),
                "strike": strike,
                "expiry": expiry_dt.date().isoformat(),
                "iv_pct": round(vol * 100),
                "entry_premium": round(entry_premium, 2),
                "exit_premium": base["exit_premium"],
                "contract_cost": round(entry_premium * 100, 2),
                "pnl": base["pnl"],
                "return_pct": base["return_pct"],
                "exit_at": int(base["exit_ms"] // 1000),
                "exits": exits,
                "bracket": {"outcome": exits["bracket"]["outcome"],
                            "stop": round(b_stop, 4), "target": round(b_target, 4),
                            "pnl": exits["bracket"]["pnl"],
                            "return_pct": exits["bracket"]["return_pct"]},
                "trail_outcome": exits["trail"]["outcome"],
                "trail_pnl": exits["trail"]["pnl"],
            })
        trades.append(row)
        if on_step:
            on_step()

    called = [t for t in trades if t["action"] in ("CALL", "PUT")]
    calls = [t for t in called if t["action"] == "CALL"]
    puts = [t for t in called if t["action"] == "PUT"]
    leaned = [t for t in trades if abs(t["predicted_move"]) >= 0.05]
    money = [t for t in called if t.get("pnl") is not None]
    gains = [t for t in money if t["pnl"] > 0]

    def rate(subset: list[dict]):
        return round(100 * len([t for t in subset if t["correct"]]) / len(subset), 1) if subset else None

    def avg(subset: list[dict], key: str):
        return round(sum(t[key] for t in subset) / len(subset), 2) if subset else None

    scored = [t for t in called if t.get("exits")]
    dual = None
    by_year = None
    if rule in ("both", "all"):
        def median(values: list[float]) -> float:
            ordered = sorted(values)
            n = len(ordered)
            if not n:
                return 0.0
            mid = n // 2
            return ordered[mid] if n % 2 else (ordered[mid - 1] + ordered[mid]) / 2

        def side_totals(rows_: list[dict], label: str) -> dict:
            pnls = [t["exits"][label]["pnl"] for t in rows_]
            rets = [t["exits"][label]["return_pct"] for t in rows_]
            risk = [t["exits"][label]["risk_pnl"] for t in rows_]
            total = round(sum(pnls), 2) if pnls else None
            best = max(pnls) if pnls else None
            top = sorted(pnls, reverse=True)
            rtotal = round(sum(risk), 2) if risk else None
            rbest = max(risk) if risk else None
            return {
                "calls": len(pnls),
                "pnl": total,
                "profitable": len([p for p in pnls if p > 0]),
                "losing": len([p for p in pnls if p <= 0]),
                "avg_return_pct": round(sum(rets) / len(rets), 1) if rets else None,
                "median_pnl": round(median(pnls), 2) if pnls else None,
                "best": round(best, 2) if best is not None else None,
                "worst": round(min(pnls), 2) if pnls else None,
                # How much of the total one trade decided.
                "best_share_pct": round(100 * best / total, 1) if best and total and total > 0 else None,
                "ex_best_pnl": round(total - best, 2) if total is not None else None,
                "top3_share_pct": round(100 * sum(top[:3]) / total, 1) if total and total > 0 else None,
                # Same trades sized so a stop-out costs about risk_usd.
                "risk_pnl": rtotal,
                "risk_median_pnl": round(median(risk), 2) if risk else None,
                "risk_best": round(rbest, 2) if rbest is not None else None,
                "risk_ex_best_pnl": round(rtotal - rbest, 2) if rtotal is not None else None,
                "risk_best_share_pct": round(100 * rbest / rtotal, 1) if rbest and rtotal and rtotal > 0 else None,
            }

        dual = {label: side_totals(scored, label) for label in ("hold", "bracket", "trail")}

        # Same trades, bucketed by the year they were opened, so it is obvious
        # which years actually carried the run and which ones gave it back.
        buckets: dict[int, list[dict]] = {}
        for t in scored:
            buckets.setdefault(datetime.fromtimestamp(t["at"], timezone.utc).year, []).append(t)
        hold_total = dual["hold"]["pnl"]
        by_year = []
        for year in sorted(buckets):
            bucket = buckets[year]
            hp = [t["exits"]["hold"]["pnl"] for t in bucket]
            bp = [t["exits"]["bracket"]["pnl"] for t in bucket]
            hr = [t["exits"]["hold"]["risk_pnl"] for t in bucket]
            year_pnl = round(sum(hp), 2)
            best = max(hp) if hp else None
            by_year.append({
                "year": year,
                "calls": len(bucket),
                "hold_pnl": year_pnl,
                "hold_best": round(best, 2) if best is not None else None,
                "hold_ex_best_pnl": round(year_pnl - best, 2) if best is not None else None,
                "hold_winners": len([p for p in hp if p > 0]),
                "bracket_pnl": round(sum(bp), 2),
                "risk_pnl": round(sum(hr), 2),
                "hold_share_pct": round(100 * year_pnl / hold_total, 1)
                if hold_total else None,
            })

    return {
        "symbol": symbol,
        "interval": interval,
        "model": model_name,
        "gates": gates or DEFAULT_GATES,
        "exit_rule": rule or exit_rule(interval),
        "dual_exit": dual,
        "by_year": by_year,
        "engine": engine or "unavailable",
        "windows": len(trades),
        "called": len(called),
        "wait_windows": len(trades) - len(called),
        "hit_rate": rate(called),
        "targets": len([t for t in called if t["outcome"] == "target"]),
        "stops": len([t for t in called if t["outcome"] == "stop"]),
        "expired": len([t for t in called if t["outcome"] == "expired"]),
        "held_to_horizon": len([t for t in called if t["outcome"] == "horizon"]),
        "calls": {"count": len(calls), "hit_rate": rate(calls)},
        "puts": {"count": len(puts), "hit_rate": rate(puts)},
        "forecast_hit_rate": round(100 * len([t for t in leaned if t["lean_right"]]) / len(leaned), 1)
        if leaned else None,
        "forecast_right": len([t for t in leaned if t["lean_right"]]),
        "forecast_scored": len(leaned),
        # Money, not just direction: one contract per signal, no commissions modelled.
        "pnl_per_contract": round(sum(t["pnl"] for t in money), 2) if money else None,
        "avg_return_pct": round(sum(t["return_pct"] for t in money) / len(money), 1) if money else None,
        "profitable_trades": len(gains),
        "losing_trades": len(money) - len(gains),
        "best_trade_pnl": round(max(t["pnl"] for t in money), 2) if money else None,
        "worst_trade_pnl": round(min(t["pnl"] for t in money), 2) if money else None,
        "avg_contract_cost": round(sum(t["contract_cost"] for t in money) / len(money), 2) if money else None,
        "avg_delta": avg(money, "delta"),
        "avg_theta_contract": avg(money, "theta_contract"),
        "avg_predicted_move": avg(called, "predicted_move"),
        "avg_actual_move": avg(called, "actual_move"),
        "base_rate": round(100 * len([t for t in trades if t["actual_move"] > 0]) / len(trades), 1)
        if trades else None,
        "horizon_candles": PRED_LEN,
        "samples": samples,
        "risk_usd": risk_usd,
        "trades": trades,
    }


def start_backtest(symbol: str, interval: str, model_name: str, samples: int,
                   checkpoints: int, gates: dict | None = None, record: bool = True,
                   rule: str | None = None, risk_usd: float = 500.0) -> str:
    job_id = uuid.uuid4().hex[:12]
    job: dict[str, Any] = {
        "id": job_id,
        "status": "running",
        "done": 0,
        "total": checkpoints,
        "symbol": symbol,
        "interval": interval,
        "gates": gates or DEFAULT_GATES,
        "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with _backtest_lock:
        if any(j.get("status") == "running" for j in _backtests.values()):
            raise HTTPException(429, "A backtest is already running — wait for it to finish.")
        _backtests[job_id] = job
        for old in list(_backtests)[:-MAX_BACKTEST_JOBS]:
            _backtests.pop(old, None)

    def bump() -> None:
        job["done"] = min(job["done"] + 1, job["total"])

    def worker() -> None:
        try:
            result = simulate_backtest(symbol, interval, model_name, samples, checkpoints,
                                       on_step=bump, gates=gates, rule=rule,
                                       risk_usd=risk_usd)
            if record:
                scoreboard.record(result)
            job.update(status="done", result=result, done=result["windows"], total=result["windows"])
        except HTTPException as exc:
            job.update(status="error", error=exc.detail)
        except Exception as exc:
            job.update(status="error", error=str(exc))

    threading.Thread(target=worker, name="backtest", daemon=True).start()
    return job_id


def start_scoreboard_run(interval: str, model_name: str, samples: int, checkpoints: int,
                         gates: dict | None = None, record: bool = True) -> str:
    """Backtest every watchlist ticker in turn, recording each into the scoreboard."""
    symbols = list(watchlist())
    job_id = uuid.uuid4().hex[:12]
    job: dict[str, Any] = {
        "id": job_id,
        "kind": "scoreboard",
        "status": "running",
        "done": 0,
        "total": len(symbols),
        "current": None,
        "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with _backtest_lock:
        if any(j.get("status") == "running" for j in _backtests.values()):
            raise HTTPException(429, "Something is already running — wait for it to finish.")
        _backtests[job_id] = job
        for old in list(_backtests)[:-MAX_BACKTEST_JOBS]:
            _backtests.pop(old, None)

    def worker() -> None:
        errors: list[dict] = []
        last_scored: dict[str, dict] = {}
        for symbol in symbols:
            job["current"] = symbol
            try:
                scored = simulate_backtest(symbol, interval, model_name, samples, checkpoints,
                                           gates=gates, rule="all")
                if record:
                    scoreboard.record(scored)
                hold = (scored.get("dual_exit") or {}).get("hold") or {}
                last_scored[symbol] = {k: scored.get(k) for k in (
                    "windows", "called", "hit_rate", "forecast_hit_rate", "base_rate",
                    "pnl_per_contract", "avg_return_pct")}
                last_scored[symbol].update({
                    "hold_pnl": hold.get("pnl"),
                    "hold_ex_best_pnl": hold.get("ex_best_pnl"),
                })
            except Exception as exc:  # keep scoring the rest
                errors.append({symbol: str(exc)[:160]})
            job["done"] += 1
        job.update(status="done", current=None, errors=errors,
                   results=last_scored,
                   gates=gates or DEFAULT_GATES,
                   result={"scored": len(scoreboard.ranked())})

    threading.Thread(target=worker, name="scoreboard", daemon=True).start()
    return job_id


# ---------------------------------------------------------------- API

# What the background alert watcher runs. Override with environment variables.
ALERT_INTERVAL = os.environ.get("ALERT_INTERVAL", "1h")
ALERT_MODEL = os.environ.get("ALERT_MODEL", "mini")
ALERT_SAMPLES = int(os.environ.get("ALERT_SAMPLES", "8"))
ALERT_LIMIT = int(os.environ.get("ALERT_LIMIT", "0"))  # 0 = every ticker in the watchlist


def _error_text(exc: Exception) -> str:
    detail = getattr(exc, "detail", None)
    return str(detail or exc)


def scan_watchlist(interval: str, model: str, samples: int, limit: int) -> dict:
    """Scan the watchlist and rank the best CALL / PUT ideas.

    Downloads run in parallel and each worker forecasts its own ticker, so the
    watchlist uses the whole machine instead of one ticker at a time. Every
    ticker still gets the same number of sample paths and the same candles.
    """
    symbols = list(watchlist())
    if limit:
        symbols = symbols[:limit]
    frame_limit = min(MODELS[model][2], LOOKBACK)

    frames: dict[str, pd.DataFrame] = {}
    failed: list[dict] = []
    _t_phase = _time.time()
    with ThreadPoolExecutor(max_workers=FETCH_WORKERS) as pool:
        futures = {pool.submit(fetch_candles_cached, s, interval, frame_limit): s for s in symbols}
        for future in as_completed(futures):
            symbol = futures[future]
            try:
                frames[symbol] = future.result()
            except Exception as exc:  # one bad ticker must not kill the scan
                failed.append({"symbol": symbol, "error": _error_text(exc)})
    print(f"[scan] fetch {len(frames)} ok / {len(failed)} failed in {_time.time() - _t_phase:.1f}s", flush=True)

    items: list[dict] = []
    with ThreadPoolExecutor(max_workers=SCAN_WORKERS) as pool:
        futures = {pool.submit(build_signal, s, interval, model, samples, frames[s]): s for s in frames}
        for future in as_completed(futures):
            symbol = futures[future]
            _t_one = _time.time()
            try:
                items.append(future.result())
            except Exception as exc:
                failed.append({"symbol": symbol, "error": _error_text(exc)})
            print(f"[scan] {symbol} signal in {_time.time() - _t_one:.1f}s", flush=True)
    print(f"[scan] total {_time.time() - _t_phase:.1f}s", flush=True)

    order = {"CALL": 0, "PUT": 0, "WAIT": 1}
    items.sort(key=lambda s: (order.get(s["action"], 1), -s["confidence"]))
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "interval": interval,
        "horizon_candles": PRED_LEN,
        "engine": items[0]["engine"] if items else "unavailable",
        "device": DEVICE,
        "scanned": len(items) + len(failed),
        "items": items,
        "failed": failed,
    }


def start_scan(interval: str, model: str, samples: int, limit: int) -> str:
    """Run a full watchlist scan in the background; returns a job id to poll."""
    global _current_scan
    sig = f"{interval}|{model}|{samples}|{limit}"
    with _scan_lock:
        # Reuse an in-flight scan instead of starting a duplicate (saves CPU).
        cur = _current_scan["id"]
        if cur and _scans.get(cur, {}).get("status") == "running":
            return cur
        # Serve a recent finished scan for the same settings: tiny host, long scans.
        for jid in reversed(list(_scans)):
            old = _scans.get(jid) or {}
            if old.get("status") == "done" and old.get("sig") == sig:
                if _time.time() - old.get("finished_at", 0.0) <= SCAN_CACHE_SEC:
                    return jid
        job_id = uuid.uuid4().hex[:12]
        job: dict[str, Any] = {
            "id": job_id,
            "status": "running",
            "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "sig": sig,
        }
        _scans[job_id] = job
        _current_scan["id"] = job_id
        for old in list(_scans)[:-MAX_SCAN_JOBS]:
            _scans.pop(old, None)

    def worker() -> None:
        try:
            result = scan_watchlist(interval, model, samples, limit)
            job.update(status="done", result=result, finished_at=_time.time())
        except Exception as exc:
            job.update(status="error", error=str(exc))

    threading.Thread(target=worker, name="scan", daemon=True).start()
    return job_id


def background_scan() -> list[dict]:
    """What the alert watcher runs on its timer."""
    return scan_watchlist(ALERT_INTERVAL, ALERT_MODEL, ALERT_SAMPLES, ALERT_LIMIT)["items"]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    alerts.start_watcher(background_scan, interval_min=alerts.INTERVAL_MIN)
    yield


app = FastAPI(title="Kronos stock signals", lifespan=lifespan)


# ---------------------------------------------------------------- private access gate
# The hosted preview is account-gated by Freebuff, which blocks phone access.
# This optional token gate lets the owner open the app without signing in,
# while keeping it closed to everyone else: requests need ?t=<token> (or a
# cookie set by a previous visit). Set APP_ACCESS_TOKEN="" to disable it.
import secrets as _secrets

_ACCESS_TOKEN_FILE = alerts.STATE_DIR / "access_token.txt"

def _load_access_token() -> str | None:
    env = os.environ.get("APP_ACCESS_TOKEN")
    if env is not None:
        env = env.strip()
        if env == "":
            return None
        return env
    try:
        tok = _ACCESS_TOKEN_FILE.read_text().strip()
        if tok:
            return tok
    except Exception:
        pass
    tok = _secrets.token_urlsafe(24)
    try:
        _ACCESS_TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)
        _ACCESS_TOKEN_FILE.write_text(tok)
    except Exception:
        pass
    return tok

ACCESS_TOKEN = _load_access_token()

if ACCESS_TOKEN:
    from starlette.middleware.base import BaseHTTPMiddleware
    from starlette.requests import Request
    from starlette.responses import Response

    class _AccessGate(BaseHTTPMiddleware):
        async def dispatch(self, request: Request, call_next):
            if request.url.path.startswith("/static") or request.url.path == "/favicon.ico":
                # static assets are harmless; gate the app shell + APIs instead
                pass
            token = request.cookies.get("tx_access") or request.query_params.get("t")
            if token != ACCESS_TOKEN:
                # allow health check unauthenticated so monitoring still works
                if request.url.path == "/api/health":
                    return await call_next(request)
                return Response(
                    "<html><body style='font-family:sans-serif;padding:2rem'>"
                    "<h2>This app is private.</h2>"
                    "<p>Open it with your personal link (it includes a secret token).</p>"
                    "</body></html>",
                    status_code=403,
                    media_type="text/html",
                )
            response = await call_next(request)
            # remember the token in a cookie so later requests don't need ?t=
            if request.query_params.get("t") == ACCESS_TOKEN:
                response.set_cookie("tx_access", ACCESS_TOKEN, max_age=60 * 60 * 24 * 365,
                                    httponly=True, samesite="lax")
            return response

    app.add_middleware(_AccessGate)


@app.get("/api/signals")
def signals(
    interval: str = Query("1h"),
    model: str = Query("mini"),
    samples: int = Query(8, ge=1, le=12),
    limit: int = Query(0, ge=0, le=MAX_WATCHLIST),  # 0 = the whole watchlist
):
    if interval not in INTERVAL_MS or model not in MODELS:
        raise HTTPException(400, "Unsupported interval or model.")
    return scan_watchlist(interval, model, samples, limit)


@app.post("/api/scan")
def scan_start(
    interval: str = Query("1h"),
    model: str = Query("mini"),
    samples: int = Query(8, ge=1, le=12),
    limit: int = Query(0, ge=0, le=MAX_WATCHLIST),
):
    if interval not in INTERVAL_MS or model not in MODELS:
        raise HTTPException(400, "Unsupported interval or model.")
    job_id = start_scan(interval, model, samples, limit)
    return {"job_id": job_id}


@app.get("/api/scan/{job_id}")
def scan_status(job_id: str):
    job = _scans.get(job_id)
    if not job:
        raise HTTPException(404, "Unknown scan job.")
    return job


@app.get("/api/forecast")
def forecast(
    symbol: str = Query("NVDA"),
    interval: str = Query("1h"),
    model: str = Query("mini"),
    samples: int = Query(8, ge=1, le=12),
):
    if symbol not in watchlist():
        raise HTTPException(400, "Add this ticker to your watchlist first.")
    if interval not in INTERVAL_MS or model not in MODELS:
        raise HTTPException(400, "Unsupported interval or model.")
    with _lock:
        fc = run_forecast(symbol, interval, model, samples)
        sig = build_signal(symbol, interval, model, samples)
    fc = dict(fc)
    fc["signal"] = sig
    return fc


class WatchAddBody(BaseModel):
    symbol: str


class BacktestBody(BaseModel):
    symbol: str
    interval: str = "1h"
    model: str = "mini"
    samples: int = 3
    checkpoints: int = 12
    # Optional entry-gate overrides, so a backtest can measure looser or tighter
    # entries than the app's live signals. Omitted = the live gates.
    gates: dict[str, Any] | None = None
    record: bool = True  # False = score it here without touching the scoreboard
    # Optional exit override, so one history can be scored several ways: "hold"
    # (run to the horizon), "bracket" (1.5x ATR stop / 2x ATR target), "trail"
    # (1.5x ATR trailing stop) or "all"/"both" to score every exit on the same
    # signals. "both" is kept as an alias of "all".
    exit: str | None = None
    # Dollar loss a stop-out should cost when trades are risk-sized (see
    # dual_exit.*.risk_pnl). One contract is still what the headline P&L uses.
    risk_usd: float = 500.0


class ScoreBody(BaseModel):
    interval: str = "1d"
    model: str = "mini"
    samples: int = 2
    windows: int = 8
    gates: dict[str, Any] | None = None
    record: bool = True


class SettingsBody(BaseModel):
    expiry: str


@app.get("/api/settings")
def settings_view():
    current = load_settings()["expiry"]
    return {
        "expiry": current,
        "options": [
            {"key": key, "extra_days": days, "selected": key == current}
            for key, days in EXPIRY_OPTIONS.items()
        ],
    }


@app.post("/api/settings")
def settings_update(body: SettingsBody):
    if body.expiry not in EXPIRY_OPTIONS:
        raise HTTPException(400, f"Expiry must be one of {', '.join(EXPIRY_OPTIONS)}.")
    return {"expiry": save_settings(body.expiry)["expiry"]}


@app.get("/api/scoreboard")
def scoreboard_view():
    rows = scoreboard.ranked()
    return {
        "rows": rows,
        "count": len(rows),
        "updated_at": scoreboard.updated_at(),
        "criteria": {
            "keep": scoreboard.KEEP_RAW,
            "drop": scoreboard.DROP_RAW,
            "min_windows": scoreboard.MIN_WINDOWS,
        },
    }


@app.post("/api/scoreboard/run")
def scoreboard_run(body: ScoreBody):
    if body.interval not in INTERVAL_MS or body.model not in MODELS:
        raise HTTPException(400, "Unsupported interval or model.")
    if not 1 <= body.samples <= 10 or not 1 <= body.windows <= 30:
        raise HTTPException(400, "Use 1-10 samples and 1-30 windows.")
    return {"job": start_scoreboard_run(body.interval, body.model, body.samples, body.windows,
                                        clean_gates(body.gates, body.interval), body.record)}


@app.post("/api/backtest")
def backtest_start(body: BacktestBody):
    symbol = body.symbol.strip().upper()
    if symbol not in watchlist():
        raise HTTPException(400, "Add this ticker to your watchlist first.")
    if body.interval not in INTERVAL_MS or body.model not in MODELS:
        raise HTTPException(400, "Unsupported interval or model.")
    if body.exit not in (None, "hold", "bracket", "trail", "both", "all"):
        raise HTTPException(400, "exit must be 'hold', 'bracket', 'trail', 'both' or 'all'.")
    if not 1 <= body.samples <= 10 or not 1 <= body.checkpoints <= 100:
        raise HTTPException(400, "Use 1-10 samples and 1-100 windows.")
    if not 10 <= body.risk_usd <= 100000:
        raise HTTPException(400, "risk_usd must be between 10 and 100,000.")
    return {"job": start_backtest(symbol, body.interval, body.model, body.samples,
                                  body.checkpoints, clean_gates(body.gates, body.interval),
                                  body.record, rule=body.exit, risk_usd=body.risk_usd)}


@app.get("/api/backtest/{job_id}")
def backtest_status(job_id: str):
    job = _backtests.get(job_id)
    if not job:
        raise HTTPException(404, "Unknown backtest job (it may have expired).")
    return job


class SubscribeBody(BaseModel):
    subscription: dict[str, Any]


@app.get("/api/watchlist")
def get_watchlist():
    items = watchlist()
    return {
        "items": [{"symbol": s, "name": n} for s, n in items.items()],
        "count": len(items),
        "max": MAX_WATCHLIST,
    }


@app.post("/api/watchlist")
def add_watchlist(body: WatchAddBody):
    symbol = body.symbol.strip().upper()
    info = lookup_symbol(symbol)  # raises 404 when Yahoo has no such ticker
    with _watchlist_lock:
        items = dict(watchlist())
        if symbol in items:
            raise HTTPException(400, f"{symbol} is already in your watchlist.")
        if len(items) >= MAX_WATCHLIST:
            raise HTTPException(400, f"Your watchlist is full at {MAX_WATCHLIST} tickers. Remove one first.")
        items[symbol] = info["name"]
        set_watchlist(items)
    return {"ok": True, "symbol": symbol, "name": info["name"], "count": len(items)}


@app.delete("/api/watchlist/{symbol}")
def remove_watchlist(symbol: str):
    symbol = symbol.strip().upper()
    with _watchlist_lock:
        items = dict(watchlist())
        if symbol not in items:
            raise HTTPException(404, f"{symbol} is not in your watchlist.")
        if len(items) == 1:
            raise HTTPException(400, "Keep at least one ticker in the watchlist.")
        items.pop(symbol)
        set_watchlist(items)
    return {"ok": True, "removed": symbol, "count": len(items)}


@app.get("/api/alerts")
def alerts_status():
    keys = alerts.ensure_vapid()
    meta = alerts.load_meta()
    return {
        "public_key": keys["public_key"],
        "subscribers": len(alerts.load_subs()),
        "interval_minutes": alerts.INTERVAL_MIN,
        "watched": f"{ALERT_MODEL} · {ALERT_INTERVAL} · {ALERT_LIMIT} stocks",
        "last_scan": meta.get("last_scan"),
        "recent": alerts.load_events()[:20],
    }


@app.post("/api/alerts/subscribe")
def alerts_subscribe(body: SubscribeBody):
    sub = body.subscription
    if not sub.get("endpoint") or not sub.get("keys"):
        raise HTTPException(400, "Subscription needs an endpoint and keys.")
    return {"ok": True, "subscribers": alerts.add_subscription(sub)}


@app.post("/api/alerts/unsubscribe")
def alerts_unsubscribe(payload: dict = Body(...)):
    removed = alerts.remove_subscription(str(payload.get("endpoint", "")))
    return {"ok": True, "removed": removed, "subscribers": len(alerts.load_subs())}


@app.post("/api/alerts/test")
def alerts_test():
    subs = alerts.load_subs()
    if not subs:
        raise HTTPException(400, "Turn alerts on for this device first.")
    payload = {
        "title": "Test alert",
        "body": "Push notifications are working.",
        "url": "/",
        "tag": "kronos-test",
    }
    return {"ok": True, "results": alerts.send_push(subs, payload)}


@app.post("/api/alerts/check")
def alerts_check():
    """Scan right now, alert any signal that just changed, and push it out."""
    return alerts.run_check(background_scan)


@app.get("/api/health")
def health(request: Request):
    """Uptime probe. Always answers, but only the key holder sees the details."""
    token = request.cookies.get("tx_access") or request.query_params.get("t")
    if ACCESS_TOKEN and token != ACCESS_TOKEN:
        return {"ok": True, "kronos": KRONOS_OK}
    return {
        "ok": True,
        "engine": f"Kronos-{DEVICE}" if KRONOS_OK else "statistical",
        "kronos": KRONOS_OK,
        "device": DEVICE,
        "models": list(MODELS),
        "note": KRONOS_ERROR,
        "tickers": list(watchlist()),
    }


@app.get("/sw.js")
def service_worker():
    return FileResponse(ROOT / "static" / "sw.js", media_type="application/javascript")


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
