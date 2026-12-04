"""Kronos-mini vs Kronos-small on the same hourly windows.

Both engines are the ONNX "lite" builds (lite/ for mini, LITE_SMALL_DIR for
small), fed identical candles and given the same number of sample paths, so any
difference in direction accuracy comes from the model weights.

Results are cached in JSON so an interrupted run resumes where it stopped.

Usage:
    LITE_SMALL_DIR=/tmp/lite_small python scripts/compare_models.py [windows_per_symbol] [samples]
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import app  # noqa: E402
import lite_engine  # noqa: E402

SMALL_DIR = Path(os.environ.get("LITE_SMALL_DIR", "/tmp/lite_small"))
PER_SYMBOL = int(sys.argv[1]) if len(sys.argv) > 1 else 3
SAMPLES = int(sys.argv[2]) if len(sys.argv) > 2 else 8
INTERVAL = os.environ.get("COMPARE_INTERVAL", "1h")
SYMBOLS = [s for s in os.environ.get(
    "COMPARE_SYMBOLS", "NVDA,AAPL,MSFT,TSLA,META,AMD,SPY,QQQ").split(",") if s]
CACHE = Path(os.environ.get("COMPARE_OUT", "/tmp/compare_models.json"))
CACHED = Path(os.environ.get("COMPARE_WINDOWS", "/tmp/hfull.pkl"))


def make_predictor(kind: str):
    """A lite predictor bound to one set of ONNX graphs."""
    saved = (lite_engine.MODEL_DIR, lite_engine.KV_DIR)
    try:
        if kind == "small":
            lite_engine.MODEL_DIR = SMALL_DIR
            lite_engine.KV_DIR = SMALL_DIR / "kv"  # absent: full decode, still correct
        return lite_engine.LitePredictor(max_context=512, threads=1)
    finally:
        lite_engine.MODEL_DIR, lite_engine.KV_DIR = saved


def forecast(pred, df: pd.DataFrame) -> np.ndarray:
    step = app.INTERVAL_MS[INTERVAL]
    last_ms = int(df["open_ms"].iloc[-1])
    x_ts = pd.Series(pd.to_datetime(df["open_ms"], unit="ms"))
    y_ts = pd.Series(pd.to_datetime([last_ms + step * (i + 1) for i in range(app.PRED_LEN)], unit="ms"))
    paths = pred.predict(
        df=df[app.COLS], x_timestamp=x_ts, y_timestamp=y_ts, pred_len=app.PRED_LEN,
        T=1.0, top_p=0.9, sample_count=SAMPLES, return_paths=True,
    )
    return np.asarray(paths)[:, :, :4]


def main() -> None:
    rows = json.loads(CACHE.read_text()) if CACHE.exists() else []
    done = {(r["symbol"], r["entry_ms"], r["model"]) for r in rows}
    import pickle

    cached = pickle.loads(CACHED.read_bytes())
    picks: dict[str, list[dict]] = {}
    for row in cached:
        if row["fc"]["interval"] != INTERVAL or row["symbol"] not in SYMBOLS:
            continue
        picks.setdefault(row["symbol"], []).append(row)
    for symbol in SYMBOLS:
        group = picks.get(symbol, [])
        if not group:
            continue
        group.sort(key=lambda r: r["entry_ms"])
        # spread the picks across the whole history instead of clustering
        idx = np.linspace(0, len(group) - 1, min(PER_SYMBOL, len(group))).round().astype(int)
        chosen = [group[i] for i in idx]
        try:
            hist = app.fetch_candles(symbol, INTERVAL, app.BACKTEST_BARS)
        except Exception as exc:
            print(f"{symbol}: no candles ({exc})", flush=True)
            continue
        for row in chosen:
            pos = hist.index[hist["open_ms"] == row["entry_ms"]]
            if not len(pos):
                print(f"{symbol}: window {row['entry_ms']} not in fresh data", flush=True)
                continue
            i = int(pos[0])
            known = hist.iloc[: i + 1].reset_index(drop=True).tail(512)
            future = hist.iloc[i + 1 : i + 1 + app.PRED_LEN]
            if len(future) < app.PRED_LEN:
                continue
            entry = float(known["close"].iloc[-1])
            actual = (float(future["close"].iloc[-1]) / entry - 1) * 100
            for kind in ("mini", "small"):
                if (symbol, row["entry_ms"], kind) in done:
                    continue
                t0 = time.time()
                try:
                    paths = forecast(make_predictor(kind), known)
                    mean_end = float(paths[:, -1, 3].mean())
                    prob_up = float(np.mean(paths[:, -1, 3] > entry))
                    predicted = (mean_end / entry - 1) * 100
                    band = np.percentile(paths[:, -1, 3], [10, 90])
                    rec = {
                        "symbol": symbol, "entry_ms": row["entry_ms"], "model": kind,
                        "actual_move": round(actual, 3),
                        "predicted_move": round(predicted, 3),
                        "prob_up": round(prob_up, 3),
                        "lo": round(float(band[0]), 3), "hi": round(float(band[1]), 3),
                        "seconds": round(time.time() - t0, 1),
                    }
                except Exception as exc:
                    rec = {"symbol": symbol, "entry_ms": row["entry_ms"], "model": kind,
                           "error": str(exc)[:200], "seconds": round(time.time() - t0, 1)}
                rows.append(rec)
                CACHE.write_text(json.dumps(rows, indent=1))
                print(f"{symbol} {row['entry_ms']} {kind}: {rec.get('predicted_move')}% "
                      f"(actual {rec['actual_move']}%) {rec.get('seconds')}s", flush=True)

    for kind in ("mini", "small"):
        got = [r for r in rows if r["model"] == kind and "error" not in r]
        if not got:
            continue
        right = sum(1 for r in got if (r["predicted_move"] > 0) == (r["actual_move"] > 0))
        avg_sec = sum(r["seconds"] for r in got) / len(got)
        print(f"\n{kind}: {len(got)} windows, direction {100 * right / len(got):.1f}%, "
              f"mean predicted {np.mean([r['predicted_move'] for r in got]):+.2f}%, "
              f"mean actual {np.mean([r['actual_move'] for r in got]):+.2f}%, "
              f"{avg_sec:.1f}s per forecast (8 samples)")
        errors = [r for r in rows if r["model"] == kind and "error" in r]
        if errors:
            print(f"  {len(errors)} failed: {errors[0]['error'][:120]}")


if __name__ == "__main__":
    main()
