"""New-signal alerting: watches for fresh CALL / PUT calls and sends web push.

The server scans on its own timer. When a ticker's action *changes* into CALL or
PUT (a genuinely new signal), the alert is stored and pushed to every device that
turned alerts on.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

log = logging.getLogger("kronos.alerts")

STATE_DIR = Path(os.environ.get("ALERT_STATE_DIR", Path(__file__).parent / "state"))
VAPID_PATH = STATE_DIR / "vapid.json"
VAPID_KEY_PATH = STATE_DIR / "vapid_private.pem"
SUBS_PATH = STATE_DIR / "subscriptions.json"
EVENTS_PATH = STATE_DIR / "events.json"
DIRECTIONS_PATH = STATE_DIR / "directions.json"          # last CALL/PUT seen per ticker
LEGACY_SIGNALS_PATH = STATE_DIR / "last_signals.json"     # older builds stored every action
META_PATH = STATE_DIR / "meta.json"

VAPID_SUB = os.environ.get("VAPID_SUB", "mailto:alerts@localhost")
INTERVAL_MIN = int(os.environ.get("ALERT_INTERVAL_MIN", "15"))
ACTIONABLE = ("CALL", "PUT")
MAX_EVENTS = 200

_watcher: threading.Thread | None = None
_watcher_lock = threading.Lock()


# ---------------------------------------------------------------- storage


def _read(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text())
    except Exception:
        return default


def _write(path: Path, value: Any, mode: int = 0o644) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    os.chmod(tmp, mode)
    tmp.replace(path)


# ---------------------------------------------------------------- keys


def _b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _public_key_b64(private) -> str:
    return _b64url(
        private.public_key().public_bytes(
            serialization.Encoding.X962,
            serialization.PublicFormat.UncompressedPoint,
        )
    )


def ensure_vapid() -> dict[str, str]:
    """Create (once) the push signing key and return the public half.

    pywebpush only accepts a Vapid object, a key *file*, or base64url DER, so the
    private key lives in a 0600 PEM file and the JSON keeps only the public key.
    """
    stored = _read(VAPID_PATH, {})
    if VAPID_KEY_PATH.exists() and stored.get("public_key"):
        return stored

    pem = stored.get("private_pem")  # earlier builds kept the key inline
    if pem:
        private = serialization.load_pem_private_key(pem.encode(), password=None)
    else:
        private = ec.generate_private_key(ec.SECP256R1())
        pem = private.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ).decode()

    STATE_DIR.mkdir(parents=True, exist_ok=True)
    VAPID_KEY_PATH.write_text(pem)
    os.chmod(VAPID_KEY_PATH, 0o600)
    keys = {"public_key": _public_key_b64(private)}
    _write(VAPID_PATH, keys)
    log.info("web-push signing key ready")
    return keys


# ---------------------------------------------------------------- subscriptions


def load_subs() -> list[dict]:
    return _read(SUBS_PATH, [])


def save_subs(subs: list[dict]) -> None:
    _write(SUBS_PATH, subs)


def add_subscription(sub: dict) -> int:
    endpoint = sub.get("endpoint")
    subs = [s for s in load_subs() if s.get("endpoint") != endpoint]
    subs.append(sub)
    save_subs(subs)
    log.info("device subscribed (%d total)", len(subs))
    return len(subs)


def remove_subscription(endpoint: str) -> int:
    subs = load_subs()
    kept = [s for s in subs if s.get("endpoint") != endpoint]
    save_subs(kept)
    return len(subs) - len(kept)


# ---------------------------------------------------------------- signal memory


def load_directions() -> dict[str, str]:
    """Last CALL/PUT seen for each ticker — WAIT is deliberately not remembered."""
    if DIRECTIONS_PATH.exists():
        return _read(DIRECTIONS_PATH, {})
    legacy = _read(LEGACY_SIGNALS_PATH, {})
    if legacy:  # upgrade from the build that stored every action
        directions = {sym: act for sym, act in legacy.items() if act in ACTIONABLE}
        _write(DIRECTIONS_PATH, directions)
        return directions
    return {}


def save_directions(directions: dict[str, str]) -> None:
    _write(DIRECTIONS_PATH, directions)


def load_events() -> list[dict]:
    return _read(EVENTS_PATH, [])


def record_events(events: list[dict]) -> None:
    if not events:
        return
    _write(EVENTS_PATH, (events + load_events())[:MAX_EVENTS])


def save_meta(meta: dict) -> None:
    _write(META_PATH, meta)


def load_meta() -> dict:
    return _read(META_PATH, {})


# ---------------------------------------------------------------- detection


def new_alerts(items: list[dict], previous: dict[str, str]) -> list[dict]:
    """Alert only when a ticker flips direction (CALL -> PUT or PUT -> CALL).

    A first sighting, a move to WAIT, and the same direction again are all quiet.
    Because only directions are remembered, CALL -> WAIT -> CALL is not a flip
    either.
    """
    created = datetime.now(timezone.utc).isoformat(timespec="seconds")
    fresh = []
    for item in items:
        action = item.get("action")
        if action not in ACTIONABLE:
            continue
        was = previous.get(item["symbol"])
        if was is None or was == action:
            continue
        fresh.append(
            {
                "symbol": item["symbol"],
                "name": item.get("name", item["symbol"]),
                "action": action,
                "confidence": item.get("confidence", 0),
                "paths_agree": item.get("paths_agree"),
                "paths_total": item.get("paths_total"),
                "entry": item.get("entry"),
                "target": item.get("target"),
                "stop": item.get("stop"),
                "contract": item.get("contract", ""),
                "option": item.get("option"),
                "expiry": item.get("expiry"),
                "expiry_label": item.get("expiry_label", ""),
                "hold": item.get("hold", ""),
                "exit_time": item.get("exit_time"),
                "engine": item.get("engine", ""),
                "flipped_from": was,
                "created_at": created,
            }
        )
    return fresh


def build_payload(alerts: list[dict]) -> dict:
    first = alerts[0]
    if len(alerts) == 1:
        agreed = (f"{first['paths_agree']}/{first['paths_total']} paths agree"
                  if first.get("paths_total") else f"setup score {first['confidence']}")
        title = f"{first['action']} {first['symbol']} · {agreed}"
        if first.get("stop") is None:
            body = (
                f"Entry {first['entry']:.2f} → hold to the horizon "
                f"({first.get('hold') or 'end of forecast'}), no stop. {first['contract']}."
            )
        else:
            body = (
                f"Entry {first['entry']:.2f} → target {first['target']:.2f}, "
                f"stop {first['stop']:.2f}. {first['contract']}."
            )
        option = first.get("option") or {}
        if option.get("contract_cost"):
            body += f" ≈ ${option['contract_cost']:,.0f} per contract."
        if first.get("flipped_from"):
            body = f"Flipped from {first['flipped_from']}. " + body
    else:
        title = f"{len(alerts)} new signals"
        body = " · ".join(f"{a['action']} {a['symbol']}" for a in alerts)
    return {
        "title": title,
        "body": body,
        "url": "/",
        "tag": f"signal-{first['symbol']}-{first['action']}",
        "alerts": alerts,
    }


# ---------------------------------------------------------------- delivery


def send_push(subscriptions: list[dict], payload: dict) -> list[dict]:
    """Push to every subscribed device. Dead subscriptions are dropped."""
    if not subscriptions:
        return []
    try:
        from pywebpush import WebPushException, webpush
    except Exception as exc:  # pywebpush not installed
        return [{"ok": False, "error": f"pywebpush not installed: {exc}"}]

    ensure_vapid()
    results: list[dict] = []
    dead: list[str] = []
    for sub in subscriptions:
        endpoint = sub.get("endpoint", "")
        try:
            webpush(
                subscription_info=sub,
                data=json.dumps(payload),
                vapid_private_key=str(VAPID_KEY_PATH),
                vapid_claims={"sub": VAPID_SUB},
                timeout=15,
            )
            results.append({"endpoint": endpoint[:60], "ok": True})
        except WebPushException as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            results.append({"endpoint": endpoint[:60], "ok": False, "status": status, "error": str(exc)[:200]})
            if status in (404, 410):
                dead.append(endpoint)
        except Exception as exc:
            results.append({"endpoint": endpoint[:60], "ok": False, "error": str(exc)[:200]})
    if dead:
        save_subs([s for s in load_subs() if s.get("endpoint") not in dead])
        log.info("removed %d dead subscription(s)", len(dead))
    return results


# ---------------------------------------------------------------- the check


def run_check(scan: Callable[[], list[dict]]) -> dict:
    """Scan once and alert only the tickers that flipped between CALL and PUT."""
    items = scan()
    seeded = not (DIRECTIONS_PATH.exists() or LEGACY_SIGNALS_PATH.exists())
    previous = load_directions()
    fresh = [] if seeded else new_alerts(items, previous)
    save_directions({i["symbol"]: i["action"] for i in items if i.get("action") in ACTIONABLE})
    results = send_push(load_subs(), build_payload(fresh)) if fresh else []
    record_events(fresh)
    save_meta(
        {
            "last_scan": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "signals": len([i for i in items if i.get("action") in ACTIONABLE]),
            "new": len(fresh),
        }
    )
    if fresh:
        log.info("new signals: %s", ", ".join(f"{a['action']} {a['symbol']}" for a in fresh))
    return {"new": fresh, "results": results, "seeded": seeded, "scanned": len(items)}


def start_watcher(scan: Callable[[], list[dict]], interval_min: int = INTERVAL_MIN,
                  first_delay: int = 60) -> None:
    """Run run_check() forever in a daemon thread (single uvicorn worker only)."""
    global _watcher
    with _watcher_lock:
        if _watcher and _watcher.is_alive():
            return

        def loop() -> None:
            time.sleep(max(5, first_delay))
            while True:
                try:
                    run_check(scan)
                except Exception:
                    log.exception("alert scan failed")
                time.sleep(max(1, interval_min) * 60)

        _watcher = threading.Thread(target=loop, name="alert-watcher", daemon=True)
        _watcher.start()
        log.info("alert watcher started (every %d min)", max(1, interval_min))
