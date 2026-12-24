from datetime import datetime, timedelta, timezone
from entry_validation import prepare_executable_entry

NOW = datetime(2026, 12, 24, 4, 35, tzinfo=timezone.utc)

def signal(direction="BUY"):
    return {
        "time": NOW - timedelta(minutes=20),
        "type": direction,
        "entry": 1533.74,
        "sl": 1482.90 if direction == "BUY" else 1584.58,
        "tp": 1737.10 if direction == "BUY" else 1330.06,
        "confidence": "HIGH",
    }

def test_buy_uses_live_price_and_recalculates_four_r_target():
    prepared, reason = prepare_executable_entry(signal(), 1535.00, NOW - timedelta(seconds=2), now=NOW)
    assert reason is None
    assert prepared["entry"] == 1535.00
    assert prepared["signal_entry"] == 1533.74
    assert round(prepared["tp"], 2) == round(1535.00 + (1535.00 - 1482.90) * 4, 2)

def test_sell_uses_live_price_and_recalculates_target():
    prepared, reason = prepare_executable_entry(signal("SELL"), 1532.50, NOW - timedelta(seconds=2), now=NOW)
    assert reason is None
    assert prepared["entry"] == 1532.50
    assert round(prepared["tp"], 2) == round(1532.50 - (1584.58 - 1532.50) * 4, 2)

def test_stale_signal_is_rejected():
    old = signal()
    old["time"] = NOW - timedelta(hours=2)
    prepared, reason = prepare_executable_entry(old, 1533.80, NOW - timedelta(seconds=2), now=NOW)
    assert prepared is None
    assert "stale" in reason

def test_large_price_gap_is_rejected():
    prepared, reason = prepare_executable_entry(signal(), 1520.00, NOW - timedelta(seconds=2), now=NOW)
    assert prepared is None
    assert "market moved" in reason

def test_stale_exchange_quote_is_rejected():
    prepared, reason = prepare_executable_entry(signal(), 1533.80, NOW - timedelta(minutes=2), now=NOW)
    assert prepared is None
    assert "quote is stale" in reason

def test_entry_on_wrong_side_of_stop_is_rejected():
    prepared, reason = prepare_executable_entry(signal(), 1480.00, NOW - timedelta(seconds=2), now=NOW)
    assert prepared is None
    assert "at or below" in reason
