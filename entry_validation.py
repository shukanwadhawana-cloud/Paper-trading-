"""Fail-closed validation for actionable signal entries."""
from datetime import datetime, timedelta, timezone

def _utc(value):
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if not isinstance(value, datetime):
        raise TypeError("timestamp must be a datetime or ISO-8601 string")
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)

def prepare_executable_entry(signal, live_price, quote_time, now=None, rr_ratio=4.0,
                             timeframe_minutes=15, max_signal_age_seconds=300,
                             max_quote_age_seconds=30, max_deviation_r=0.20):
    """Return (live-price-adjusted signal, None), or (None, rejection reason).

    signal['time'] is the candle OPEN time; the strategy reference entry is
    that candle's close. Require a recently closed candle, fresh exchange
    quote, and <=0.20R drift before recording an actionable paper trade.
    """
    now = _utc(now or datetime.now(timezone.utc))
    signal_open = _utc(signal["time"])
    candle_close = signal_open + timedelta(minutes=timeframe_minutes)
    quote_time = _utc(quote_time)
    try:
        live_price = float(live_price)
        signal_entry = float(signal["entry"])
        sl = float(signal["sl"])
    except (TypeError, ValueError, KeyError) as exc:
        return None, f"invalid signal/quote price: {exc}"
    if live_price <= 0 or signal_entry <= 0 or sl <= 0:
        return None, "non-positive price in signal or live quote"
    signal_age = (now - candle_close).total_seconds()
    if signal_age < -5:
        return None, f"signal candle has not closed yet ({signal_age:.1f}s)"
    if signal_age > max_signal_age_seconds:
        return None, f"signal is stale ({signal_age:.0f}s after candle close)"
    quote_age = (now - quote_time).total_seconds()
    if quote_age < -5 or quote_age > max_quote_age_seconds:
        return None, f"exchange quote is stale or future-dated ({quote_age:.1f}s old)"
    direction = str(signal.get("type", "")).upper()
    if direction == "BUY":
        planned_risk, actual_risk = signal_entry - sl, live_price - sl
        if planned_risk <= 0 or actual_risk <= 0:
            return None, "BUY live price is at or below the stop-loss"
    elif direction == "SELL":
        planned_risk, actual_risk = sl - signal_entry, sl - live_price
        if planned_risk <= 0 or actual_risk <= 0:
            return None, "SELL live price is at or above the stop-loss"
    else:
        return None, f"unsupported direction: {direction!r}"
    deviation_r = abs(live_price - signal_entry) / planned_risk
    if deviation_r > max_deviation_r:
        return None, f"market moved {deviation_r:.2f}R from signal close (limit {max_deviation_r:.2f}R)"
    prepared = dict(signal)
    prepared["signal_entry"] = signal_entry
    prepared["entry"] = live_price
    prepared["quote_time"] = quote_time
    prepared["signal_age_seconds"] = signal_age
    prepared["entry_deviation_r"] = deviation_r
    prepared["tp"] = live_price + actual_risk * rr_ratio if direction == "BUY" else live_price - actual_risk * rr_ratio
    return prepared, None
