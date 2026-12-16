"""
Trade Execution Service

Executes buy/sell trades and updates holdings
"""

import logging
from decimal import Decimal, InvalidOperation
from typing import Optional

from django.db import transaction

from core.models import Advisor, Holding, Trade

logger = logging.getLogger(__name__)


def _fmt_usd(value) -> str:
    """Format dollars for logs (2 dp; avoids float / long-Decimal string noise)."""
    if value is None:
        return "n/a"
    try:
        d = value if isinstance(value, Decimal) else Decimal(str(value))
        d = d.quantize(Decimal("0.01"))
    except (InvalidOperation, TypeError, ValueError):
        return str(value)
    return format(d, ".2f")


def _lock_fund(fund):
    """Row-lock Profile for cash updates; return fresh instance."""
    # of=("self",): never FOR UPDATE a nullable outer join (Postgres).
    return type(fund).objects.select_for_update(of=("self",)).get(pk=fund.pk)


def _lock_holding(holding_pk, fund_pk):
    """
    Row-lock a Holding by pk for this fund.

    Uses of=("self",) and no select_related — Postgres rejects FOR UPDATE on the
    nullable side of an outer join (e.g. discovery / fund FKs via select_related).
    """
    try:
        locked = (
            Holding.objects.select_for_update(of=("self",))
            .get(pk=holding_pk, fund_id=fund_pk, shares__gt=0)
        )
    except Holding.DoesNotExist:
        return None
    return locked


def _sync_fund_cash(fund, locked_fund) -> None:
    """Keep caller's in-memory fund.cash aligned with DB after a locked write."""
    fund.cash = locked_fund.cash


def tranche_sell_plan(shares, tranches, price, tranche_dollars):
    """
    One dollar tranche of whole shares. Always leave at least one share.

    Returns (shares_to_sell, tranches_after), or None when the stub stays put
    (count already zero, only one share left, or the tranche cannot buy a share).

    A full tranche that still leaves a share drops the count by one.
    A tranche that would take the last share sells down to that share and
    sets the count to zero.
    """
    held = int(shares or 0)
    count = int(tranches or 0)
    if count <= 0 or held <= 1:
        return None
    try:
        px = price if isinstance(price, Decimal) else Decimal(str(price or 0))
        budget = (
            tranche_dollars
            if isinstance(tranche_dollars, Decimal)
            else Decimal(str(tranche_dollars or 0))
        )
    except (InvalidOperation, TypeError, ValueError):
        return None
    if px <= 0 or budget <= 0:
        return None
    want = int(budget / px)
    if want < 1:
        return None
    room = held - 1
    if want <= room:
        return want, max(0, count - 1)
    return room, 0


def execute_sell_holding(sa, fund, holding, explanation):
    """
    Sell entire holding at current quote.

    Cash credit and holding delete run under select_for_update so concurrent
    SA / force_sell / fund_watch cannot clobber each other's cash writes.
    Quote refresh stays outside the lock (network I/O).
    """
    # Latest price (network — outside lock)
    holding.stock.refresh()
    stock_ref = holding.stock
    sell_price = stock_ref.price
    holding_pk = holding.pk

    logger.info(
        f"Trade: {fund.name} selling {holding.shares} shares of {stock_ref.symbol} "
        f"at ${_fmt_usd(sell_price)}. {explanation}"
    )

    with transaction.atomic():
        locked_fund = _lock_fund(fund)
        locked_holding = _lock_holding(holding_pk, fund.pk)
        if locked_holding is None:
            logger.warning(
                "Trade: %s sell skipped — holding %s gone or empty (concurrent sell?)",
                fund.name,
                holding_pk,
            )
            _sync_fund_cash(fund, locked_fund)
            return

        cost_basis = locked_holding.average_price or Decimal("0")
        shares_ref = locked_holding.shares
        discovery_ref = locked_holding.discovery
        proceeds = Decimal(str(shares_ref)) * Decimal(str(sell_price or 0))

        locked_fund.cash = (locked_fund.cash or Decimal("0")) + proceeds
        locked_holding.delete()

        trade = Trade()
        trade.sa = sa
        trade.user = locked_fund.user  # TODO: Remove. Required for backward compatibility temp
        trade.fund = locked_fund
        trade.action = "SELL"
        trade.stock = stock_ref
        trade.discovery = discovery_ref
        trade.price = sell_price
        trade.shares = shares_ref
        trade.cost = cost_basis  # Store cost basis for P&L calculation
        trade.explanation = explanation
        trade.save()

        locked_fund.save(update_fields=["cash"])
        _sync_fund_cash(fund, locked_fund)


def execute_sell_tranche(sa, fund, holding, explanation) -> bool:
    """
    Sell one average_spend tranche at the current quote. Keep the holding.

    Leaves at least one share so the name, discovery, and rebuy stay alive.
    Average cost is unchanged. Returns True when a sell was written.
    """
    if not getattr(fund, "spread", None):
        logger.warning(
            "Trade: %s tranche sell skipped — fund has no spread",
            getattr(fund, "name", fund),
        )
        return False
    holding.stock.refresh()
    stock_ref = holding.stock
    sell_price = stock_ref.price
    holding_pk = holding.pk
    tranche_dollars = fund.average_spend()

    with transaction.atomic():
        locked_fund = _lock_fund(fund)
        locked_holding = _lock_holding(holding_pk, fund.pk)
        if locked_holding is None:
            logger.warning(
                "Trade: %s tranche sell skipped — holding %s gone or empty",
                fund.name,
                holding_pk,
            )
            _sync_fund_cash(fund, locked_fund)
            return False

        plan = tranche_sell_plan(
            locked_holding.shares,
            locked_holding.tranches,
            sell_price,
            tranche_dollars,
        )
        if plan is None:
            logger.info(
                "Trade: %s tranche sell skipped for %s "
                "(shares=%s tranches=%s price=%s tranche=%s)",
                fund.name,
                stock_ref.symbol,
                locked_holding.shares,
                locked_holding.tranches,
                _fmt_usd(sell_price),
                _fmt_usd(tranche_dollars),
            )
            _sync_fund_cash(fund, locked_fund)
            return False

        sell_n, tranches_after = plan
        cost_basis = locked_holding.average_price or Decimal("0")
        discovery_ref = locked_holding.discovery
        proceeds = Decimal(sell_n) * Decimal(str(sell_price or 0))

        logger.info(
            "Trade: %s selling %s of %s shares of %s at $%s "
            "(tranche $%s, tranches %s → %s). %s",
            fund.name,
            sell_n,
            locked_holding.shares,
            stock_ref.symbol,
            _fmt_usd(sell_price),
            _fmt_usd(tranche_dollars),
            locked_holding.tranches,
            tranches_after,
            explanation,
        )

        locked_fund.cash = (locked_fund.cash or Decimal("0")) + proceeds
        locked_holding.shares = int(locked_holding.shares) - sell_n
        locked_holding.tranches = tranches_after
        locked_holding.save(update_fields=["shares", "tranches"])

        trade = Trade()
        trade.sa = sa
        trade.user = locked_fund.user
        trade.fund = locked_fund
        trade.action = "SELL"
        trade.stock = stock_ref
        trade.discovery = discovery_ref
        trade.price = sell_price
        trade.shares = sell_n
        trade.cost = cost_basis
        trade.explanation = explanation
        trade.save()

        locked_fund.save(update_fields=["cash"])
        _sync_fund_cash(fund, locked_fund)
        holding.shares = locked_holding.shares
        holding.tranches = locked_holding.tranches
        return True


def execute_buy(
    sa,
    fund,
    stock,
    allowance,
    explanation="",
    force=False,
    discovery=None,
    *,
    count_tranche=True,
):
    """
    Buy with allowance at current quote.

    Cash debit and holding update run under select_for_update so concurrent
    processes cannot overwrite each other's cash via stale in-memory fund rows.
    """
    # Latest price (network — outside lock)
    stock.refresh()

    if stock.price == 0.0:
        logger.warning(f"Trade: no price for {stock.symbol}")
        return

    price = stock.price

    with transaction.atomic():
        locked_fund = _lock_fund(fund)
        cash = locked_fund.cash or Decimal("0")

        spend = allowance
        if spend > cash:
            logger.warning(f"{locked_fund.name} low on cash ${_fmt_usd(cash)}")
            spend = cash

        shares = int(spend / price)
        if shares == 0:
            logger.info(
                f"Trade: {locked_fund.name} NOT buying shares of {stock.symbol}. Can't afford any"
            )
            _sync_fund_cash(fund, locked_fund)
            return

        holding = (
            Holding.objects.select_for_update(of=("self",))
            .filter(fund_id=locked_fund.pk, stock=stock)
            .first()
        )
        if holding is None:
            holding = Holding()
            holding.shares = 0
            holding.average_price = Decimal("0")
            holding.tranches = 0

        # No buy if have shares (surrender allowance for subsequent purchases)
        if shares - holding.shares <= 0 and not force:
            logger.info(
                f"{locked_fund.name} already has {holding.shares} {stock.symbol} shares"
            )
            _sync_fund_cash(fund, locked_fund)
            return

        if not force:
            shares -= holding.shares

        cost = shares * price
        if cash < cost:
            logger.info(
                f"Trade: {locked_fund.name} NOT buying shares of {stock.symbol}. Not enough cash"
            )
            _sync_fund_cash(fund, locked_fund)
            return

        logger.info(
            f"Trade: {locked_fund.name} buying {shares} shares of {stock.symbol} "
            f"at ${_fmt_usd(price)}. Holding {holding.shares}"
        )

        locked_fund.cash = cash - cost

        trade = Trade()
        trade.sa = sa
        trade.user = locked_fund.user  # TODO: Remove. Required for backward compatibility temp
        trade.fund = locked_fund
        trade.action = "BUY"
        trade.stock = stock
        trade.discovery = discovery
        trade.price = price
        trade.shares = shares
        trade.explanation = explanation
        trade.save()

        holding.fund = locked_fund
        holding.user = locked_fund.user  # TODO: Remove. Required for backward compatibility temp
        holding.stock = stock
        # Forward-only population: persist origin discovery for new/legacy-unlinked holdings.
        if discovery is not None and holding.discovery_id is None:
            holding.discovery = discovery
        old_shares = holding.shares
        old_avg = holding.average_price or Decimal("0")
        holding.shares += shares

        if holding.shares > 0:
            total_cost = (old_avg * Decimal(old_shares)) + (price * shares)
            holding.average_price = total_cost / Decimal(holding.shares)
        else:
            holding.average_price = price

        # Tranche count: first buy on an empty position = 1; each add increments.
        # Top-ups pass count_tranche=False so a gap fill is not another tranche.
        if old_shares <= 0:
            holding.tranches = 1
        elif count_tranche:
            holding.tranches = int(holding.tranches or 0) + 1

        holding.save()
        locked_fund.save(update_fields=["cash"])
        _sync_fund_cash(fund, locked_fund)


def execute_buy_exact_shares(
    sa,
    fund,
    stock,
    shares: int,
    explanation: str = "",
    discovery=None,
    *,
    replace_discovery: bool = False,
) -> Optional[Holding]:
    """
    Buy an exact share count at the current quote (cash must cover notional).

    Unlike execute_buy (allowance-based), used for cross-fund transfers.
    When replace_discovery is True, holding.discovery is set to discovery even if
    already set (so the receiving fund uses the new User discovery / default SIs).

    Cash debit is row-locked (same race fix as execute_buy / execute_sell_holding).
    """
    shares = int(shares)
    if shares <= 0:
        logger.info("Trade: %s NOT buying %s — shares must be positive", fund.name, stock.symbol)
        return None

    stock.refresh()
    if not stock.price or stock.price <= 0:
        logger.warning("Trade: no price for %s", stock.symbol)
        return None

    price = stock.price
    cost = price * Decimal(shares)

    with transaction.atomic():
        locked_fund = _lock_fund(fund)
        cash = locked_fund.cash or Decimal("0")
        if cash < cost:
            logger.info(
                "Trade: %s NOT buying %s shares of %s — need $%s have $%s",
                locked_fund.name,
                shares,
                stock.symbol,
                _fmt_usd(cost),
                _fmt_usd(cash),
            )
            _sync_fund_cash(fund, locked_fund)
            return None

        holding = (
            Holding.objects.select_for_update(of=("self",))
            .filter(fund_id=locked_fund.pk, stock=stock)
            .first()
        )
        if holding is None:
            holding = Holding()
            holding.shares = 0
            holding.average_price = Decimal("0")
            holding.tranches = 0

        logger.info(
            "Trade: %s buying %s shares of %s at $%s (exact). Holding %s",
            locked_fund.name,
            shares,
            stock.symbol,
            _fmt_usd(price),
            holding.shares,
        )

        locked_fund.cash = cash - cost

        trade = Trade()
        trade.sa = sa
        trade.user = locked_fund.user
        trade.fund = locked_fund
        trade.action = "BUY"
        trade.stock = stock
        trade.discovery = discovery
        trade.price = price
        trade.shares = shares
        trade.explanation = (explanation or "")[:256]
        trade.save()

        holding.fund = locked_fund
        holding.user = locked_fund.user
        holding.stock = stock
        if discovery is not None and (holding.discovery_id is None or replace_discovery):
            holding.discovery = discovery

        old_shares = int(holding.shares or 0)
        old_avg = holding.average_price or Decimal("0")
        holding.shares = old_shares + shares
        if holding.shares > 0:
            total_cost = (old_avg * Decimal(old_shares)) + (price * Decimal(shares))
            holding.average_price = total_cost / Decimal(holding.shares)
        else:
            holding.average_price = price

        # Transfers / exact buys: empty receiver = 1st buy; add to existing increments.
        if old_shares <= 0:
            holding.tranches = 1
        else:
            holding.tranches = int(holding.tranches or 0) + 1

        holding.save()
        locked_fund.save(update_fields=["cash"])
        _sync_fund_cash(fund, locked_fund)
        return holding


class TransferError(Exception):
    """Raised when a cross-fund holding transfer cannot proceed."""


def transfer_holding(
    sa,
    from_fund,
    to_fund,
    stock,
    *,
    explanation: Optional[str] = None,
) -> dict:
    """
    Move an entire holding from one fund to another at the current mark.

    - Seller realizes P&L vs average cost (honest sell at mark).
    - Buyer opens/adds at mark with a new User discovery (default SIs).
    - Source discovery / SIs are left untouched for other funds still on that discovery.
    - Risk gate is not applied (ops / sleeve transfer).
    """
    if from_fund.id == to_fund.id:
        raise TransferError("from_fund and to_fund must differ")

    holding = (
        Holding.objects.filter(fund=from_fund, stock=stock, shares__gt=0)
        .select_related("stock", "discovery")
        .first()
    )
    if holding is None:
        raise TransferError(f"{from_fund.name} has no {stock.symbol} holding")

    stock.refresh()
    if not stock.price or stock.price <= 0:
        raise TransferError(f"No usable price for {stock.symbol}")

    shares = int(holding.shares)
    price = stock.price
    notional = price * Decimal(shares)
    avg = holding.average_price or Decimal("0")

    if to_fund.cash < notional:
        raise TransferError(
            f"{to_fund.name} needs ${_fmt_usd(notional)} cash "
            f"(has ${_fmt_usd(to_fund.cash)})"
        )

    from_name = from_fund.name or f"fund#{from_fund.id}"
    to_name = to_fund.name or f"fund#{to_fund.id}"
    sell_explanation = (explanation or f"Transfer to {to_name} at mark")[:256]
    buy_explanation = (explanation or f"Transfer from {from_name} at mark")[:256]
    discovery_explanation = (
        f"Transfer from {from_name} to {to_name} at mark "
        f"({shares} @ ${_fmt_usd(price)})"
    )

    # Import here to avoid circular imports at module load.
    from core.models import Discovery
    from core.services.advisors.user import User

    try:
        advisor_row = Advisor.objects.get(python_class="User")
    except Advisor.DoesNotExist as exc:
        raise TransferError("User advisor row missing") from exc

    with transaction.atomic():
        from_fund = type(from_fund).objects.select_for_update(of=("self",)).get(
            pk=from_fund.pk
        )
        to_fund = type(to_fund).objects.select_for_update(of=("self",)).get(
            pk=to_fund.pk
        )

        holding = (
            Holding.objects.select_for_update(of=("self",))
            .filter(fund=from_fund, stock=stock, shares__gt=0)
            .first()
        )
        if holding is None or int(holding.shares) != shares:
            raise TransferError(
                f"{from_name} {stock.symbol} holding changed during transfer"
            )

        stock.refresh()
        if not stock.price or stock.price <= 0:
            raise TransferError(f"No usable price for {stock.symbol}")
        price = stock.price
        notional = price * Decimal(shares)
        if to_fund.cash < notional:
            raise TransferError(
                f"{to_name} needs ${_fmt_usd(notional)} cash "
                f"(has ${_fmt_usd(to_fund.cash)})"
            )

        user_adv = User(advisor_row)
        created = user_adv.discovered(sa, stock.symbol, discovery_explanation)
        if created is None:
            raise TransferError(f"User.discovered failed for {stock.symbol}")

        discovery = (
            Discovery.objects.filter(sa=sa, stock=stock, advisor=advisor_row)
            .order_by("-created", "-id")
            .first()
        )
        if discovery is None:
            raise TransferError(f"No User discovery created for {stock.symbol}")

        execute_sell_holding(sa, from_fund, holding, sell_explanation)
        bought = execute_buy_exact_shares(
            sa,
            to_fund,
            stock,
            shares,
            explanation=buy_explanation,
            discovery=discovery,
            replace_discovery=True,
        )
        if bought is None:
            raise TransferError(f"Buy failed on {to_name} after sell — check cash/price")

    logger.info(
        "Transfer: %s → %s %s x%s @ $%s (avg was $%s)",
        from_name,
        to_name,
        stock.symbol,
        shares,
        _fmt_usd(price),
        _fmt_usd(avg),
    )
    return {
        "symbol": stock.symbol,
        "shares": shares,
        "price": price,
        "notional": notional,
        "from_avg": avg,
        "from_fund": from_name,
        "to_fund": to_name,
        "discovery_id": discovery.id,
        "sell_explanation": sell_explanation,
        "buy_explanation": buy_explanation,
    }
