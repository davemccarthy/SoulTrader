"""Unit tests for smart-buy range router and force_buy price band (no network)."""
from decimal import Decimal

from core.services.smart_buy import (
    SmartBuyWindow,
    dip_entry_ceiling,
    evaluate_smart_buy,
    improvement_pct,
    price_band_block_reason,
)


def test_improvement_positive_when_cheaper():
    assert improvement_pct(100, 98.5) == Decimal("1.5")


def test_dip_ceiling_urgency():
    low, high = Decimal("90"), Decimal("100")
    early = dip_entry_ceiling(low, high, elapsed_s=30)
    mid = dip_entry_ceiling(low, high, elapsed_s=180)
    late = dip_entry_ceiling(low, high, elapsed_s=400)
    assert early < mid < late
    assert early == low + (high - low) * Decimal("0.333333")


def test_cheap_waits_for_uptick():
    # Into lower third but still falling / not bullish.
    prices = [100, 99, 98, 97, 96, 95, 94, 93]
    d = evaluate_smart_buy(prices, elapsed_s=0)
    assert d.ready
    assert d.mode == "uptick"
    assert not d.buy
    assert "wait uptick" in d.reason


def test_cheap_buys_on_uptick():
    # Below early ceiling, last votes mostly up.
    prices = [100, 95, 90, 88, 87, 88, 89, 90, 91]
    d = evaluate_smart_buy(prices, elapsed_s=0)
    assert d.ready
    assert d.current <= d.entry_ceiling
    assert d.mode == "uptick"
    assert d.buy
    assert d.reason == "cheap+uptick"


def test_extended_waits_for_dip():
    # Grind up into upper half — should hunt a dip, not chase.
    prices = [90, 91, 92, 93, 94, 95, 96, 97, 98]
    d = evaluate_smart_buy(prices, elapsed_s=0)
    assert d.ready
    assert d.mode == "dip"
    assert not d.buy
    assert "wait dip" in d.reason


def test_dip_then_uptick_buys():
    # Spike, pull under mid urgency ceiling, then bounce → buy.
    prices = [90, 92, 94, 96, 98, 100, 97, 94, 92, 90, 91, 92, 93, 94]
    d = evaluate_smart_buy(prices, elapsed_s=200)
    assert d.ready
    assert d.current <= d.entry_ceiling
    assert d.mode == "uptick"
    assert d.buy
    assert d.reason == "cheap+uptick"


def test_urgency_relaxes_ceiling_into_mid():
    prices = [90, 91, 92, 93, 94, 95, 96, 97, 96.5]
    early = evaluate_smart_buy(prices, elapsed_s=30)
    later = evaluate_smart_buy(prices, elapsed_s=200)
    assert early.mode == "dip"
    assert early.entry_ceiling < later.entry_ceiling
    # Mid urgency can flip 96.5 from dip-hunt into cheap/uptick wait.
    assert later.mode in ("uptick", "dip")


def test_window_seed_and_push():
    w = SmartBuyWindow(max_samples=10, min_samples=4)
    seed = w.seed([10, 11, 12, 13, 14, 15])
    assert seed.ready
    assert len(w.prices) == 6
    d = w.push(14, elapsed_s=10)
    assert d.current == Decimal("14")
    assert len(w.prices) == 7


def test_price_band_blocks_above_max():
    assert price_band_block_reason(Decimal("156"), max_price=Decimal("155"))
    assert price_band_block_reason(Decimal("155"), max_price=Decimal("155")) is None
    assert price_band_block_reason(Decimal("149"), min_price=Decimal("150"))
    assert (
        price_band_block_reason(
            Decimal("152"), min_price=Decimal("150"), max_price=Decimal("155")
        )
        is None
    )


def test_noise_range_under_max_fills_when_not_falling():
    # ~5c coil under max-price (NFLX-style) — should not require perfect uptick.
    prices = [59.87, 59.90, 59.91, 59.89, 59.90, 59.91, 59.90, 59.905]
    d = evaluate_smart_buy(prices, elapsed_s=30, max_price=Decimal("60"))
    assert d.ready
    assert d.mode == "band"
    assert d.buy
    assert "noise range under max-price" in d.reason


def test_start_blocks_fill_at_or_above_quote():
    # Same tape that would be cheap+uptick, but the print is the start quote.
    prices = [100, 95, 90, 88, 87, 88, 89, 90, 91]
    blocked = evaluate_smart_buy(prices, elapsed_s=0, start_price=Decimal("91"))
    assert blocked.ready and not blocked.buy
    assert blocked.mode == "dip"
    assert "at/above start" in blocked.reason
    above = evaluate_smart_buy(prices, elapsed_s=0, start_price=Decimal("90"))
    assert not above.buy
    assert above.mode == "dip"


def test_under_start_buys_uptick_even_when_extended():
    # Grind that the range router calls a dip. Still under the launch quote
    # and the last votes are up, so this is the fill.
    prices = [90, 91, 92, 93, 94, 95, 96, 97, 98]
    plain = evaluate_smart_buy(prices, elapsed_s=0)
    gated = evaluate_smart_buy(prices, elapsed_s=0, start_price=Decimal("100"))
    assert plain.mode == "dip" and not plain.buy
    assert gated.ready and gated.buy
    assert gated.mode == "uptick"
    assert gated.reason == "under start+uptick"


def test_under_start_waits_while_falling():
    prices = [100, 99, 98, 97, 96, 95, 94, 93]
    d = evaluate_smart_buy(prices, elapsed_s=0, start_price=Decimal("100"))
    assert d.ready and not d.buy
    assert d.mode == "uptick"
    assert d.reason == "under start; wait uptick"


def test_band_hold_does_not_fill_at_or_above_start():
    prices = [59.87, 59.88, 59.89, 59.90, 59.91, 59.92, 59.93, 59.925]
    held = evaluate_smart_buy(
        prices,
        elapsed_s=90,
        max_price=Decimal("60"),
        start_price=Decimal("59.90"),
    )
    assert held.ready and not held.buy
    assert "at/above start" in held.reason
    cheaper = evaluate_smart_buy(
        prices,
        elapsed_s=90,
        max_price=Decimal("60"),
        start_price=Decimal("60"),
    )
    assert cheaper.buy
    assert cheaper.mode == "band"


def test_under_max_held_fills_without_uptick():
    # Extended inside a toy range but under max-price for 90s+ → fill.
    prices = [59.87, 59.88, 59.89, 59.90, 59.91, 59.92, 59.93, 59.925]
    early = evaluate_smart_buy(prices, elapsed_s=30, max_price=Decimal("60"))
    held = evaluate_smart_buy(prices, elapsed_s=90, max_price=Decimal("60"))
    assert early.ready
    assert held.ready and held.buy
    assert held.mode == "band"
    assert held.reason == "under max-price; held"


if __name__ == "__main__":
    test_improvement_positive_when_cheaper()
    test_dip_ceiling_urgency()
    test_cheap_waits_for_uptick()
    test_cheap_buys_on_uptick()
    test_extended_waits_for_dip()
    test_dip_then_uptick_buys()
    test_urgency_relaxes_ceiling_into_mid()
    test_window_seed_and_push()
    test_price_band_blocks_above_max()
    test_noise_range_under_max_fills_when_not_falling()
    test_under_max_held_fills_without_uptick()
    test_start_blocks_fill_at_or_above_quote()
    test_under_start_buys_uptick_even_when_extended()
    test_under_start_waits_while_falling()
    test_band_hold_does_not_fill_at_or_above_start()
    print("ok")
