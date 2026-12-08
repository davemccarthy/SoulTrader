"""
Force Buy Management Command

Buy one symbol into a named fund. Spends one spread tranche (Profile.average_spend)
from that fund's cash. Writes a User Advisor discovery with the given explanation
and User/AdvisorBase default sell instructions (PEAKED / rebuy / descending trend).
Pass --no-si for hold-forever sleeves (e.g. sector ETF books) that must not auto-exit.

ETFs are created directly. Stock.create() rejects NYSE Arca, which is where the
sector ETFs trade.

Usage:
    python manage.py force_buy XLK --funds FOFS --explanation "Technology"
    python manage.py force_buy XLK --funds FOFS --explanation "Technology" --dry-run
    python manage.py force_buy XLK --funds SECTS --explanation "Technology" --topup 0.10
    python manage.py force_buy XLK --funds FOFS --explanation "Technology" --no-si
    python manage.py force_buy MRVL --funds PULSE --explanation "manual" --wait-trend
    python manage.py force_buy NKE --funds PULSE --explanation "manual" --wait-trend --dry-run
    python manage.py force_buy LITE --funds PULSE --explanation "manual" --smart-buy --dry-run
    python manage.py force_buy NVDA --funds PONY --explanation "manual" --smart-buy --max-price 155
"""

import logging
import time
from decimal import Decimal, InvalidOperation

import yfinance as yf
from django.core.management.base import BaseCommand, CommandError
from django.utils import timezone

from core.models import Advisor, Discovery, Holding, Profile, SellInstruction, SmartAnalysis, Stock
from core.services.advisors.advisor import AdvisorBase
from core.services.execution import execute_buy
from core.services.short_term_trend import (
    DEFAULT_TREND_POLL_S,
    DEFAULT_TREND_VOTES,
    PriceTrendWindow,
)
from core.services.smart_buy import (
    DEFAULT_LOOKBACK_MINUTES,
    DEFAULT_RANGE_SAMPLES,
    DEFAULT_SMART_BUY_TIMEOUT_S,
    DEFAULT_SMART_POLL_S,
    SmartBuyWindow,
    improvement_pct,
    price_band_block_reason,
)

logger = logging.getLogger(__name__)

TRADE_EXPLANATION_MAX = 256
DEFAULT_WAIT_TREND_TIMEOUT_S = 600.0


def _yahoo_profile(symbol):
    """Company, exchange, and last price. Exchange is stored, not used as a gate."""
    ticker = yf.Ticker(symbol)
    info = ticker.info or {}
    company = info.get("longName") or info.get("shortName") or ""
    exchange = info.get("fullExchangeName") or info.get("exchange") or ""
    fast = ticker.fast_info
    price = None
    if fast is not None:
        price = fast.get("lastPrice") or fast.get("regularMarketPrice")
    return (company or "")[:200], (exchange or "")[:32], _as_price(price)


def _yahoo_lookback_closes(symbol, *, minutes: int = DEFAULT_LOOKBACK_MINUTES):
    """
    Recent 1m closes to seed smart-buy range (B: longer lookback than command start).
    Falls back to empty list when Yahoo has no intraday tape.
    """
    minutes = max(int(minutes), 1)
    ticker = yf.Ticker(symbol)
    hist = None
    try:
        hist = ticker.history(period="1d", interval="1m", prepost=True)
    except Exception:
        hist = None
    if hist is None or getattr(hist, "empty", True):
        try:
            hist = ticker.history(period="1d", interval="1m")
        except Exception:
            hist = None
    if hist is None or getattr(hist, "empty", True):
        return []
    closes = []
    try:
        series = hist["Close"].dropna().tail(minutes)
    except Exception:
        return []
    for value in series.tolist():
        px = _as_price(value)
        if px is not None:
            closes.append(px)
    return closes


def _as_price(value):
    if not value:
        return None
    try:
        price = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        return None
    if price <= 0:
        return None
    return price


def _planned_buy_shares(allowance, cash, price, held_shares):
    """
    Share count execute_buy will add when force=False.

    Target size is int(spend / price) with spend capped by cash. Existing
    shares count toward that target, so a full tranche is not bought twice.
    """
    allowance = allowance or Decimal("0")
    cash = cash or Decimal("0")
    held = int(held_shares or 0)
    if price is None or price <= 0 or cash <= 0 or allowance <= 0:
        return 0
    spend = allowance if allowance <= cash else cash
    target = int(spend / price)
    if target <= 0:
        return 0
    buy = target - held
    if buy <= 0:
        return 0
    if cash < buy * price:
        return 0
    return buy


def _parse_limit_price(raw, *, flag: str):
    """Parse an optional --min-price / --max-price decimal, or None if blank."""
    text = (raw or "").strip() if isinstance(raw, str) else raw
    if text is None or text == "":
        return None
    px = _as_price(text)
    if px is None:
        raise CommandError(f"{flag} must be a positive price")
    return px


class Command(BaseCommand):
    help = "Force buy one symbol into a named fund at one spread tranche"

    def add_arguments(self, parser):
        parser.add_argument(
            "symbol",
            type=str,
            help="Symbol to buy (one per invocation, so the explanation stays with that sleeve)",
        )
        parser.add_argument(
            "--funds",
            type=str,
            required=True,
            help="Fund to buy into (Profile.name, exact match). Required.",
        )
        parser.add_argument(
            "--explanation",
            type=str,
            required=True,
            help='Sleeve text stored on the discovery (e.g. "Technology")',
        )
        parser.add_argument(
            "--dry-run",
            action="store_true",
            help="Show the tranche, share count, and cash impact without buying",
        )
        parser.add_argument(
            "--topup",
            type=str,
            default="",
            help="Attach TOPUP at this fund fraction (0.10 = 10%% of wealth). Blank skips it.",
        )
        parser.add_argument(
            "--topup-band",
            type=str,
            default="0.02",
            help="TOPUP band under the target (0.02 = buy at 98%% of target dollars).",
        )
        parser.add_argument(
            "--no-si",
            action="store_true",
            help="Skip User default sell instructions (hold-forever sleeves).",
        )
        parser.add_argument(
            "--wait-trend",
            action="store_true",
            help=(
                "Poll every 10s until short-term ups > downs over 6 votes "
                "(3-3 hold), then buy. Works with --dry-run (logs would-buy only). "
                "Same helper as pulse_agent."
            ),
        )
        parser.add_argument(
            "--wait-trend-timeout",
            type=float,
            default=DEFAULT_WAIT_TREND_TIMEOUT_S,
            metavar="SECONDS",
            help=f"Max seconds to wait for trend (default {DEFAULT_WAIT_TREND_TIMEOUT_S:.0f}).",
        )
        parser.add_argument(
            "--smart-buy",
            action="store_true",
            help=(
                "Seed ~15m of 1m closes, then poll. Buy only under the launch "
                "quote, and only on a short-term uptick. A print at or above "
                "that quote keeps waiting. Mutually exclusive with --wait-trend. "
                "Works with --dry-run. Default timeout 0 = until buy or Ctrl+C."
            ),
        )
        parser.add_argument(
            "--smart-buy-timeout",
            type=float,
            default=DEFAULT_SMART_BUY_TIMEOUT_S,
            metavar="SECONDS",
            help=(
                "Max seconds for --smart-buy "
                f"(default {DEFAULT_SMART_BUY_TIMEOUT_S:.0f} = no limit)."
            ),
        )
        parser.add_argument(
            "--smart-buy-lookback",
            type=int,
            default=DEFAULT_LOOKBACK_MINUTES,
            metavar="MINUTES",
            help=f"1m bars to seed range (default {DEFAULT_LOOKBACK_MINUTES}).",
        )
        parser.add_argument(
            "--min-price",
            type=str,
            default="",
            metavar="PRICE",
            help=(
                "Optional floor: with --smart-buy/--wait-trend, veto triggers below "
                "this and keep polling; without a waiter, abort if live is below."
            ),
        )
        parser.add_argument(
            "--max-price",
            type=str,
            default="",
            metavar="PRICE",
            help=(
                "Optional ceiling: with --smart-buy/--wait-trend, veto triggers above "
                "this and keep polling (chase continues); without a waiter, abort "
                "if live is above."
            ),
        )

    def handle(self, *args, **options):
        symbol = (options["symbol"] or "").upper().strip()
        fund_name = (options["funds"] or "").strip()
        explanation = " ".join((options["explanation"] or "").split()).strip()
        dry_run = options["dry_run"]
        no_si = bool(options.get("no_si"))
        wait_trend = bool(options.get("wait_trend"))
        wait_timeout = float(options.get("wait_trend_timeout") or DEFAULT_WAIT_TREND_TIMEOUT_S)
        smart_buy = bool(options.get("smart_buy"))
        smart_timeout = float(
            options.get("smart_buy_timeout")
            if options.get("smart_buy_timeout") is not None
            else DEFAULT_SMART_BUY_TIMEOUT_S
        )
        smart_lookback = int(
            options.get("smart_buy_lookback") or DEFAULT_LOOKBACK_MINUTES
        )
        min_price = _parse_limit_price(options.get("min_price"), flag="--min-price")
        max_price = _parse_limit_price(options.get("max_price"), flag="--max-price")
        topup_weight, topup_band = self._parse_topup(options)

        if not symbol:
            raise CommandError("You must provide a symbol to buy")
        if not fund_name:
            raise CommandError("You must provide --funds (Profile.name)")
        if not explanation:
            raise CommandError("You must provide --explanation (the sleeve text)")
        if wait_trend and smart_buy:
            raise CommandError("Use either --wait-trend or --smart-buy, not both")
        if min_price is not None and max_price is not None and min_price > max_price:
            raise CommandError("--min-price cannot be greater than --max-price")

        try:
            fund = Profile.objects.get(name=fund_name)
        except Profile.DoesNotExist:
            raise CommandError(f"Fund (profile) not found: {fund_name!r}")
        except Profile.MultipleObjectsReturned:
            raise CommandError(f"More than one fund named {fund_name!r}")

        if not fund.spread or fund.spread not in Profile.SPREAD:
            raise CommandError(
                f"{fund.name} has no spread. Set spread (MICRO, SMALL, ...) before force_buy."
            )

        self._warn_fund_setup(fund)

        try:
            advisor = Advisor.objects.get(python_class="User")
        except Advisor.DoesNotExist:
            raise CommandError("User Advisor not found")
        except Advisor.MultipleObjectsReturned:
            raise CommandError("More than one advisor with python_class User")

        allowance = fund.average_spend()
        cash = fund.cash or Decimal("0")
        holding = (
            Holding.objects.filter(fund=fund, stock__symbol=symbol)
            .select_related("stock", "discovery")
            .first()
        )
        held = holding.shares if holding else 0
        _company, _exchange, price = _yahoo_profile(symbol)

        if dry_run:
            self.stdout.write(self.style.WARNING("DRY RUN - No trade will be executed"))

        self._report_plan(symbol, fund, explanation, allowance, cash, price, held)
        buy_shares = _planned_buy_shares(allowance, cash, price, held)
        if price is None:
            raise CommandError(f"No price for {symbol}")
        if buy_shares <= 0:
            self._report_no_buy(fund, symbol, allowance, cash, price, held)
            self._attach_topup_if_held(holding, symbol, topup_weight, topup_band, dry_run)
            return

        if wait_trend and wait_timeout <= 0:
            raise CommandError("--wait-trend-timeout must be positive")
        if smart_buy and smart_timeout < 0:
            raise CommandError("--smart-buy-timeout must be >= 0 (0 = no limit)")
        if smart_buy and smart_lookback <= 0:
            raise CommandError("--smart-buy-lookback must be positive")

        band_txt = self._format_price_band(min_price, max_price)
        if band_txt:
            self.stdout.write(f"Price band: {band_txt}")

        # Dry-run: optional wait via Yahoo (no DB stock / no execute_buy).
        if dry_run:
            wait_detail = None
            start_quote = price
            if wait_trend:
                wait_detail = self._wait_for_trend(
                    symbol,
                    get_price=lambda: _yahoo_profile(symbol)[2],
                    timeout_s=wait_timeout,
                    poll_s=DEFAULT_TREND_POLL_S,
                    votes=DEFAULT_TREND_VOTES,
                    min_price=min_price,
                    max_price=max_price,
                )
                _c, _e, price = _yahoo_profile(symbol)
                buy_shares = _planned_buy_shares(allowance, cash, price, held)
                if price is None or buy_shares <= 0:
                    if price is None:
                        raise CommandError(f"No price for {symbol} after trend wait")
                    self._report_no_buy(fund, symbol, allowance, cash, price, held)
                    self._attach_topup_if_held(holding, symbol, topup_weight, topup_band, dry_run)
                    return
            elif smart_buy:
                wait_detail = self._wait_for_smart_buy(
                    symbol,
                    get_price=lambda: _yahoo_profile(symbol)[2],
                    timeout_s=smart_timeout,
                    poll_s=DEFAULT_SMART_POLL_S,
                    lookback_minutes=smart_lookback,
                    start_quote=start_quote,
                    min_price=min_price,
                    max_price=max_price,
                )
                _c, _e, price = _yahoo_profile(symbol)
                buy_shares = _planned_buy_shares(allowance, cash, price, held)
                if price is None or buy_shares <= 0:
                    if price is None:
                        raise CommandError(f"No price for {symbol} after smart-buy wait")
                    self._report_no_buy(fund, symbol, allowance, cash, price, held)
                    self._attach_topup_if_held(holding, symbol, topup_weight, topup_band, dry_run)
                    return
            else:
                blocked = price_band_block_reason(
                    price, min_price=min_price, max_price=max_price
                )
                if blocked:
                    raise CommandError(
                        f"Would not buy {symbol} at ${price}: {blocked}"
                    )
            cost = buy_shares * price
            would = (
                f"Would buy {buy_shares} {symbol} for {fund.name} "
                f"at ${price:.2f} (cost ${cost:,.2f}, cash left ${cash - cost:,.2f})"
            )
            if wait_detail:
                would += f" [{wait_detail}]"
            if smart_buy and start_quote and price:
                would += (
                    f" improvement={improvement_pct(start_quote, price):+.2f}% "
                    f"vs start ${start_quote:.2f}"
                )
            self.stdout.write(self.style.WARNING(would))
            if topup_weight is not None:
                self.stdout.write(
                    self.style.WARNING(
                        f"Would attach TOPUP value1={topup_weight} value2={topup_band}"
                    )
                )
            if no_si:
                self.stdout.write(self.style.WARNING("Would skip default sell instructions (--no-si)"))
            else:
                self.stdout.write(
                    "Would attach User default SIs: "
                    + ", ".join(t[0] for t in AdvisorBase.sell_instructions)
                )
            return

        stock, created_stock = self._ensure_stock(symbol, advisor, explanation)
        stock.refresh()
        price = stock.price if stock.price and stock.price > 0 else None
        buy_shares = _planned_buy_shares(allowance, cash, price, held)
        if price is None or buy_shares <= 0:
            self._drop_unused_stock(stock, created_stock)
            if price is None:
                raise CommandError(f"No price for {symbol}")
            self._report_no_buy(fund, symbol, allowance, cash, price, held)
            self._attach_topup_if_held(holding, symbol, topup_weight, topup_band, dry_run)
            return

        if wait_trend:

            def _live_price():
                stock.refresh()
                return stock.price if stock.price and stock.price > 0 else None

            trend_detail = self._wait_for_trend(
                symbol,
                get_price=_live_price,
                timeout_s=wait_timeout,
                poll_s=DEFAULT_TREND_POLL_S,
                votes=DEFAULT_TREND_VOTES,
                min_price=min_price,
                max_price=max_price,
            )
            explanation = f"{explanation} | trend {trend_detail}"
            stock.refresh()
            price = stock.price if stock.price and stock.price > 0 else None
            buy_shares = _planned_buy_shares(allowance, cash, price, held)
            if price is None or buy_shares <= 0:
                self._drop_unused_stock(stock, created_stock)
                if price is None:
                    raise CommandError(f"No price for {symbol} after trend wait")
                self._report_no_buy(fund, symbol, allowance, cash, price, held)
                self._attach_topup_if_held(holding, symbol, topup_weight, topup_band, dry_run)
                return

        if smart_buy:
            start_quote = price

            def _live_price():
                stock.refresh()
                return stock.price if stock.price and stock.price > 0 else None

            smart_detail = self._wait_for_smart_buy(
                symbol,
                get_price=_live_price,
                timeout_s=smart_timeout,
                poll_s=DEFAULT_SMART_POLL_S,
                lookback_minutes=smart_lookback,
                start_quote=start_quote,
                min_price=min_price,
                max_price=max_price,
            )
            stock.refresh()
            price = stock.price if stock.price and stock.price > 0 else None
            buy_shares = _planned_buy_shares(allowance, cash, price, held)
            if price is None or buy_shares <= 0:
                self._drop_unused_stock(stock, created_stock)
                if price is None:
                    raise CommandError(f"No price for {symbol} after smart-buy wait")
                self._report_no_buy(fund, symbol, allowance, cash, price, held)
                self._attach_topup_if_held(holding, symbol, topup_weight, topup_band, dry_run)
                return
            improv = (
                improvement_pct(start_quote, price) if start_quote else Decimal("0")
            )
            explanation = (
                f"{explanation} | smart {smart_detail} "
                f"improvement={improv:+.2f}% vs start"
            )
        else:
            # Immediate buy: hard gate (no chase to wait under/over the band).
            blocked = price_band_block_reason(
                price, min_price=min_price, max_price=max_price
            )
            if blocked:
                self._drop_unused_stock(stock, created_stock)
                raise CommandError(f"Not buying {symbol} at ${price}: {blocked}")

        sa = self._latest_sa()
        discovery = holding.discovery if holding and holding.discovery_id else None
        created_discovery = False
        if discovery is None:
            discovery = Discovery.objects.create(
                sa=sa,
                stock=stock,
                price=price,
                advisor=advisor,
                explanation=explanation,
                weight=Decimal("1.0"),
            )
            created_discovery = True
            self.stdout.write(
                f"Discovery {discovery.id} on session {sa.id} via {advisor.name}"
            )
        else:
            self.stdout.write(
                f"Keeping discovery {discovery.id}: {discovery.explanation}"
            )

        execute_buy(
            sa,
            fund,
            stock,
            allowance,
            explanation[:TRADE_EXPLANATION_MAX],
            discovery=discovery,
        )

        holding = (
            Holding.objects.filter(fund=fund, stock=stock, shares__gt=0)
            .select_related("discovery")
            .first()
        )
        if holding is None:
            if created_discovery:
                discovery.delete()
            self._drop_unused_stock(stock, created_stock)
            raise CommandError(f"Buy did not open a {symbol} holding in {fund.name}")

        fund.refresh_from_db(fields=["cash"])
        self.stdout.write(
            self.style.SUCCESS(
                f"Bought {symbol} for {fund.name}: {holding.shares} shares "
                f"@ ${holding.average_price:.2f}, cash ${fund.cash:,.2f}"
            )
        )
        live_discovery = holding.discovery or discovery
        self._attach_default_sell_instructions(live_discovery, no_si=no_si)
        self._attach_topup(live_discovery, topup_weight, topup_band, dry_run=False)

    def _format_price_band(self, min_price, max_price) -> str:
        if min_price is None and max_price is None:
            return ""
        lo = f"${min_price}" if min_price is not None else "-inf"
        hi = f"${max_price}" if max_price is not None else "+inf"
        return f"{lo} .. {hi}"

    def _wait_for_trend(
        self,
        symbol: str,
        *,
        get_price,
        timeout_s: float,
        poll_s: float,
        votes: int,
        min_price=None,
        max_price=None,
    ) -> str:
        """Poll until ups > downs over `votes` comparisons, or raise on timeout."""
        window = PriceTrendWindow(votes=votes)
        deadline = time.monotonic() + float(timeout_s)
        band = self._format_price_band(min_price, max_price)
        band_note = f"; band {band}" if band else ""
        self.stdout.write(
            f"Waiting for short-term trend on {symbol} "
            f"(poll={poll_s:.0f}s votes={votes}; ups>downs; "
            f"timeout={timeout_s:.0f}s{band_note})"
        )
        while True:
            price = get_price()
            if price is None or price <= 0:
                self.stdout.write(self.style.WARNING(f"{symbol}: no price; retry"))
            else:
                vote = window.push(price)
                self.stdout.write(f"{symbol} last=${price} trend[{vote.detail}]")
                if vote.ready and vote.bullish:
                    blocked = price_band_block_reason(
                        price, min_price=min_price, max_price=max_price
                    )
                    if blocked:
                        self.stdout.write(
                            self.style.WARNING(
                                f"Trend ok {symbol} but blocked ({blocked}); keep waiting"
                            )
                        )
                    else:
                        self.stdout.write(
                            self.style.SUCCESS(f"Trend ok {symbol}: {vote.detail}")
                        )
                        return vote.detail
            if time.monotonic() >= deadline:
                raise CommandError(
                    f"Trend wait timed out for {symbol} after {timeout_s:.0f}s"
                )
            time.sleep(float(poll_s))

    def _wait_for_smart_buy(
        self,
        symbol: str,
        *,
        get_price,
        timeout_s: float,
        poll_s: float,
        lookback_minutes: int,
        start_quote,
        min_price=None,
        max_price=None,
    ) -> str:
        """
        Seed lookback range, then poll until price is under the start
        quote and the short-term tape is an uptick.

        timeout_s <= 0 means no deadline (Ctrl+C to abort).
        Optional min/max veto a trigger and keep chasing.
        """
        window = SmartBuyWindow(max_samples=DEFAULT_RANGE_SAMPLES)
        seed = _yahoo_lookback_closes(symbol, minutes=lookback_minutes)
        decision = window.seed(
            seed, max_price=max_price, start_price=start_quote
        )
        seed_n = len(window.prices)
        start_txt = f"${start_quote:.2f}" if start_quote else "n/a"
        timeout_txt = "none (Ctrl+C)" if timeout_s <= 0 else f"{timeout_s:.0f}s"
        band = self._format_price_band(min_price, max_price)
        band_note = f"; band {band}" if band else ""
        under = f"; fill only under {start_txt}" if start_quote else ""
        self.stdout.write(
            f"Smart-buy {symbol}: seeded {seed_n}/{lookback_minutes} 1m closes; "
            f"start={start_txt}{under}; poll={poll_s:.0f}s; timeout={timeout_txt}{band_note}"
        )
        if seed_n:
            self.stdout.write(f"{symbol} seed {decision.detail}")
        else:
            self.stdout.write(
                self.style.WARNING(
                    f"{symbol}: no Yahoo 1m lookback; warming from live polls only"
                )
            )

        t0 = time.monotonic()
        deadline = None if timeout_s <= 0 else (t0 + float(timeout_s))

        # Seed can already say buy. Still take one live print so the fill is
        # a fresh quote checked against the start price.
        while True:
            price = get_price()
            elapsed = time.monotonic() - t0
            if price is None or price <= 0:
                self.stdout.write(self.style.WARNING(f"{symbol}: no price; retry"))
            else:
                decision = window.push(
                    price,
                    elapsed_s=elapsed,
                    max_price=max_price,
                    start_price=start_quote,
                )
                improv = ""
                if start_quote and price:
                    improv = f" improv={improvement_pct(start_quote, price):+.2f}%"
                self.stdout.write(f"{symbol} last=${price}{improv} {decision.detail}")
                if decision.ready and decision.buy:
                    blocked = price_band_block_reason(
                        price, min_price=min_price, max_price=max_price
                    )
                    if blocked:
                        self.stdout.write(
                            self.style.WARNING(
                                f"Smart-buy ok {symbol} but blocked ({blocked}); "
                                "keep chasing"
                            )
                        )
                    else:
                        self.stdout.write(
                            self.style.SUCCESS(
                                f"Smart-buy ok {symbol}: {decision.detail}"
                            )
                        )
                        return decision.detail
            if deadline is not None and time.monotonic() >= deadline:
                raise CommandError(
                    f"Smart-buy timed out for {symbol} after {timeout_s:.0f}s"
                )
            time.sleep(float(poll_s))

    def _parse_topup(self, options):
        raw = (options.get("topup") or "").strip()
        if not raw:
            return None, None
        try:
            weight = Decimal(raw)
            band = Decimal((options.get("topup_band") or "0.02").strip())
        except InvalidOperation:
            raise CommandError("--topup and --topup-band must be decimals such as 0.10 and 0.02")
        if weight <= 0 or weight > 1:
            raise CommandError("--topup must be a fund fraction from 0 to 1 (0.10 = 10%)")
        if band < 0 or band >= 1:
            raise CommandError("--topup-band must be from 0 up to, but not including, 1")
        return weight, band

    def _attach_topup_if_held(self, holding, symbol, weight, band, dry_run):
        if weight is None:
            return
        if holding is None or not holding.discovery_id:
            self.stdout.write(
                self.style.WARNING(f"No {symbol} discovery to attach TOPUP to")
            )
            return
        self._attach_topup(holding.discovery, weight, band, dry_run)

    def _attach_default_sell_instructions(self, discovery, *, no_si: bool) -> None:
        """Attach User/AdvisorBase defaults when discovery has no SIs yet."""
        if discovery is None or no_si:
            if no_si and discovery is not None:
                self.stdout.write(
                    f"Skipped default SIs on discovery {discovery.id} (--no-si)"
                )
            return
        if SellInstruction.objects.filter(discovery=discovery).exists():
            self.stdout.write(
                f"Discovery {discovery.id} already has sell instructions; left as-is"
            )
            return
        created = []
        for instruction_type, value1, value2 in AdvisorBase.sell_instructions:
            SellInstruction.objects.create(
                discovery=discovery,
                instruction=instruction_type,
                value1=Decimal(str(value1)) if value1 is not None else None,
                value2=Decimal(str(value2)) if value2 is not None else None,
            )
            created.append(instruction_type)
        self.stdout.write(
            self.style.SUCCESS(
                f"Attached User default SIs on discovery {discovery.id}: "
                + ", ".join(created)
            )
        )

    def _attach_topup(self, discovery, weight, band, dry_run):
        if weight is None or discovery is None:
            return
        existing = SellInstruction.objects.filter(
            discovery=discovery, instruction="TOPUP"
        ).first()
        if existing is not None:
            self.stdout.write(
                f"TOPUP already on discovery {discovery.id}: "
                f"value1={existing.value1} value2={existing.value2}"
            )
            return
        if dry_run:
            self.stdout.write(
                self.style.WARNING(
                    f"Would attach TOPUP value1={weight} value2={band} "
                    f"on discovery {discovery.id}"
                )
            )
            return
        SellInstruction.objects.create(
            discovery=discovery,
            instruction="TOPUP",
            value1=weight,
            value2=band,
        )
        self.stdout.write(
            self.style.SUCCESS(
                f"Attached TOPUP on discovery {discovery.id}: "
                f"{weight} of fund, band {band}"
            )
        )

    def _report_no_buy(self, fund, symbol, allowance, cash, price, held):
        spend = allowance if allowance <= cash else cash
        target = int(spend / price) if price and spend > 0 else 0
        if held > 0 and target <= held:
            self.stdout.write(
                self.style.WARNING(
                    f"{fund.name} already holds {held} {symbol} at this tranche. Nothing to buy."
                )
            )
            return
        self.stdout.write(
            self.style.WARNING(
                f"Cannot buy {symbol} for {fund.name}: "
                f"cash ${cash:,.2f}, tranche ${allowance:,.2f}, price ${price:.2f}."
            )
        )

    def _report_plan(self, symbol, fund, explanation, allowance, cash, price, held):
        price_text = f"${price:.2f}" if price else "no price"
        buy_shares = _planned_buy_shares(allowance, cash, price, held)
        self.stdout.write(
            f"{symbol} {fund.name}: tranche ${allowance:,.2f}  cash ${cash:,.2f}  "
            f"price {price_text}  held {held}  buy {buy_shares}"
        )
        self.stdout.write(f"  explanation: {explanation}")

    def _drop_unused_stock(self, stock, created_stock):
        if not created_stock:
            return
        if Holding.objects.filter(stock=stock).exists():
            return
        if Discovery.objects.filter(stock=stock).exists():
            return
        symbol = stock.symbol
        stock.delete()
        self.stdout.write(f"Removed unused stock {symbol}")

    def _warn_fund_setup(self, fund):
        if not fund.enabled:
            self.stdout.write(
                self.style.WARNING(
                    f"{fund.name} is disabled. smartanalyse will not refresh it "
                    "unless you pass the fund name."
                )
            )
        if fund.sentiment_enabled():
            self.stdout.write(
                self.style.WARNING(
                    f"{fund.name} sentiment is {fund.sentiment}. "
                    "Equity purge can sell these holdings."
                )
            )
        if list(fund.advisors or []):
            self.stdout.write(
                self.style.WARNING(
                    f"{fund.name} advisors={list(fund.advisors)}. "
                    "Discovery buys can enter this fund."
                )
            )

    def _latest_sa(self):
        sa = SmartAnalysis.objects.order_by("-id").first()
        if sa is not None:
            self.stdout.write(f"Using SmartAnalysis session {sa.id}")
            return sa
        sa = SmartAnalysis.objects.create(
            username="force_buy",
            started=timezone.now(),
        )
        self.stdout.write(f"Created SmartAnalysis session {sa.id} for force buy")
        return sa

    def _ensure_stock(self, symbol, advisor, sector_label):
        """
        Return the Stock row, creating it when missing.

        Does not use Stock.create(), which drops symbols outside the national
        exchange list. Existing rows keep their company, exchange, and sector.
        """
        stock = Stock.objects.filter(symbol=symbol).first()
        if stock is not None:
            return stock, False

        company, exchange, _price = _yahoo_profile(symbol)
        stock = Stock(
            symbol=symbol,
            advisor=advisor,
            company=company,
            exchange=exchange,
            sector=(sector_label or "")[:100],
        )
        stock.save()
        logger.info("force_buy created stock %s (%s)", symbol, sector_label)
        self.stdout.write(f"Created stock {symbol} ({exchange or 'exchange unknown'})")
        return stock, True
