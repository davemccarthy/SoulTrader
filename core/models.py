"""
Core Models for SoulTrader

Based on analysis.py design - 8 simple models, SQL-first approach

TODO: Implement these models based on your analysis.py classes:
    - Stock
    - Advisor  
    - SmartAnalysis
    - Discovery
    - Recommendation
    - Consensus
    - Holding
    - Trade

Reference your /Users/davidmccarthy/Development/scratch/analysis.py for the structure.
"""

from django.db import models
from django.contrib.auth.models import User
from django.contrib.postgres.fields import ArrayField
from django.utils import timezone
from datetime import timedelta, datetime as dt_class, date as date_class, time as time_class
from decimal import Decimal
from typing import Optional

from core.services.health.risk_matrix import RISK_LEVELS

import yfinance as yf
import logging

# Your models go here
# Keep them simple and aligned with your SQL queries in analysis.py

# Profile / user settings
class Profile(models.Model):

    # Depicts asperational number of stock in portfolio
    SPREAD = {
        "MEGA": 100,
        "LARGE": 60,
        "MEDIUM": 40,
        "SMALL": 25,
        "MICRO": 15,
        "NANO": 10,
    }

    # Target equity fraction of wealth (cash + holdings MV).
    # DISABLED = no sentiment-driven buy/sell (no equity target).
    SENTIMENT = {
        "STRONG_BULL": 1,
        "BULL": 0.8,
        "STAG": 0.6,
        "BEAR": 0.4,
        "STRONG_BEAR": 0.0,
        "DISABLED": None,
    }

    # Cap-recycle min profit: 2% of one average_spend tranche
    # (1-tranche needs >2% P&L; 2-tranche >1%; …).
    RECYCLE_PROFIT_OF_TRANCHE = Decimal("0.02")

    # Discovery buys blocked when equity_ratio >= sentiment + buffer (capped at 1.0).
    EQUITY_BUY_BUFFER = Decimal("0.10")

    # Equity purge uses overshoot bands in core.services.sentiment (tranche-% P&L).

    user = models.ForeignKey(User, on_delete=models.DO_NOTHING)
    name = models.CharField(max_length=120, blank=True, default="")
    created = models.DateTimeField(null=True, blank=True, auto_now_add=True)
    description = models.TextField(blank=True, default="")
    enabled = models.BooleanField(default=True)
    # UI fund pickers only — hidden funds still trade / count when enabled.
    visible = models.BooleanField(default=True)
    advisors = ArrayField(models.CharField(max_length=100), default=list, blank=True)
    risk = models.CharField(max_length=20, choices=[(key, key) for key in RISK_LEVELS], default='MODERATE')
    spread = models.CharField(max_length=10, choices=[(key, key) for key in SPREAD.keys()], null=True, blank=True)
    sentiment = models.CharField(
        max_length=16,
        choices=[(key, key) for key in SENTIMENT.keys()],
        null=False,
        default="DISABLED",
    )
    investment = models.DecimalField(max_digits=10, decimal_places=2, default=Decimal('100000.00'))
    cash = models.DecimalField(max_digits=10, decimal_places=2, default=Decimal('100000.00'))

    def average_spend(self):
        num_stocks = Decimal(Profile.SPREAD[self.spread])
        return self.investment / num_stocks

    def sentiment_enabled(self) -> bool:
        """False when sentiment is DISABLED (or legacy AUTO) — no cap recycle / buy gate."""
        key = (self.sentiment or "DISABLED").upper()
        return key not in ("DISABLED", "AUTO")

    def equity_target(self) -> Optional[Decimal]:
        """
        Target holdings MV / wealth for this fund's sentiment.
        None when sentiment is DISABLED (no equity policy).
        """
        if not self.sentiment_enabled():
            return None
        key = self.sentiment or "STAG"
        raw = Profile.SENTIMENT.get(key, Profile.SENTIMENT["STAG"])
        if raw is None:
            return None
        return Decimal(str(raw))

    def holdings_market_value(self) -> Decimal:
        """Sum of shares × last price for this fund's holdings."""
        total = Decimal("0")
        for holding in Holding.objects.filter(fund=self, shares__gt=0).select_related("stock"):
            if holding.stock and holding.stock.price is not None:
                total += Decimal(str(holding.shares)) * Decimal(str(holding.stock.price))
        return total

    def wealth(self) -> Decimal:
        """Cash + holdings market value."""
        return (self.cash or Decimal("0")) + self.holdings_market_value()

    def equity_ratio(self) -> Decimal:
        """Holdings MV / wealth. 0 when wealth <= 0."""
        w = self.wealth()
        if w <= 0:
            return Decimal("0")
        return self.holdings_market_value() / w

    def at_or_over_equity_cap(self) -> bool:
        """
        True when equity_ratio >= sentiment equity target (purge threshold).
        Always False when sentiment is DISABLED.
        """
        target = self.equity_target()
        if target is None:
            return False
        return self.equity_ratio() >= target

    def equity_buy_threshold(self) -> Optional[Decimal]:
        """
        Equity ratio above which discovery buys are blocked.
        sentiment target + EQUITY_BUY_BUFFER, capped at 1.0.
        None when sentiment is DISABLED.
        """
        target = self.equity_target()
        if target is None:
            return None
        cap = target + Profile.EQUITY_BUY_BUFFER
        if cap > Decimal("1"):
            cap = Decimal("1")
        return cap

    def at_or_over_equity_buy_cap(self) -> bool:
        """
        True when equity_ratio >= buy threshold (sentiment + buffer).
        Always False when sentiment is DISABLED.
        """
        threshold = self.equity_buy_threshold()
        if threshold is None:
            return False
        return self.equity_ratio() >= threshold

    def min_recycle_profit(self) -> Decimal:
        """
        Dollar floor to recycle a holding when over the equity cap.
        Equal to RECYCLE_PROFIT_OF_TRANCHE × average_spend (2% of one tranche).
        """
        return (self.average_spend() * Profile.RECYCLE_PROFIT_OF_TRANCHE).quantize(
            Decimal("0.01")
        )

    def risk_floors(self) -> dict:
        """min_stability and min_opportunity for this profile's risk band."""
        from core.services.health.risk_matrix import risk_floors_for

        return risk_floors_for(self.risk)

    def min_stability(self) -> float:
        return self.risk_floors()["min_stability_score"]

    def min_opportunity(self) -> float:
        return self.risk_floors()["min_opportunity_score"]


# External advisor services (pairs with python class)
class Advisor(models.Model):
    # Discovery run order. Lower runs first.
    PRIORITY_VERY_HIGH = 1
    PRIORITY_HIGH = 2
    PRIORITY_NORMAL = 3
    PRIORITY_LOW = 4
    PRIORITY_VERY_LOW = 5
    PRIORITY_CHOICES = [
        (PRIORITY_VERY_HIGH, "Very high"),
        (PRIORITY_HIGH, "High"),
        (PRIORITY_NORMAL, "Normal"),
        (PRIORITY_LOW, "Low"),
        (PRIORITY_VERY_LOW, "Very low"),
    ]

    name = models.CharField(max_length=100, unique=True)
    python_class = models.CharField(max_length=100, unique=True)
    description = models.TextField(blank=True, default="")
    enabled = models.BooleanField(default=True)
    endpoint = models.CharField(max_length=500, default="")
    key = models.CharField(max_length=255, default="")
    blob = models.TextField(blank=True, default="")
    weight = models.DecimalField(max_digits=5, decimal_places=2, default=1.0)  # Win rate
    priority = models.PositiveSmallIntegerField(
        choices=PRIORITY_CHOICES,
        default=PRIORITY_NORMAL,
        help_text="Discovery run order. Very high runs first, Very low last.",
    )

    def is_enabled(self):
        self.refresh_from_db(fields=['enabled'])
        return self.enabled


# East-coast national exchanges only (exclude OTC, regional, etc.)
# NMS=NASDAQ Global Select, NYQ=NYSE, NAS=NASDAQ, NYS=NYSE MKT, NGM=NASDAQ Global Market, NCM=NASDAQ Capital Market
NATIONAL_EXCHANGES = ('NMS', 'NYQ', 'NAS', 'NYS', 'NGM', 'NCM')

# Basic stock at the core of everything
class Stock(models.Model):
    symbol = models.CharField(max_length=10, unique=True)
    company = models.CharField(max_length=200, blank=True, default="")
    exchange = models.CharField(max_length=32, blank=True, default="")
    sector = models.CharField(max_length=100, blank=True, default="")
    industry = models.CharField(max_length=200, blank=True, default="")
    website = models.URLField(blank=True, default="")
    beta = models.DecimalField(max_digits=5, decimal_places=2, null=True, blank=True)
    price = models.DecimalField(max_digits=10, decimal_places=2, default=0.0)
    # Prior regular-session close — pairs with price for day change % (holdings Session view).
    previous_close = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    advisor = models.ForeignKey(Advisor, on_delete=models.DO_NOTHING, null=True, blank=True, default=None)
    updated = models.DateTimeField(auto_now=True)

    @classmethod
    def create(cls, symbol, advisor):

        logger = logging.getLogger(__name__)

        # Create base class
        stock = cls(symbol=symbol, advisor=advisor)

        try:
            ticker = yf.Ticker(symbol)
            info = ticker.info

            # Company
            company = info.get('longName') or info.get('shortName') or info.get('name')
            if company:
                stock.company = company[:200]

            # Exchange
            exchange = info.get('fullExchangeName') or info.get('exchange')
            if exchange:
                stock.exchange = exchange[:32]

            # Exclude non–east-coast national (e.g. OTC)
            exchange_code = info.get('exchange')
            if exchange_code not in NATIONAL_EXCHANGES:
                logger.warning(
                    "Stock.create: excluded %s (exchange=%s); only national exchanges allowed: %s",
                    symbol,
                    exchange_code or "(unknown)",
                    ", ".join(NATIONAL_EXCHANGES),
                )
                return None

            # Sector
            sector = info.get('sector')
            if sector:
                stock.sector = sector[:100]

            # Industry
            industry = info.get('industry')
            if industry:
                stock.industry = industry[:200]

            # Website
            website = info.get('website')
            if website:
                stock.website = website[:200]  # URLField will validate URL format

            # Beta
            beta = info.get('beta')
            if beta is not None:
                try:
                    stock.beta = Decimal(str(beta))
                except (ValueError, TypeError):
                    pass

            stock.save()

        except Exception as e:
            logger.warning(f"Could not fetch info for {symbol}: {e}")

        return stock

    def calc_trend(self, period="1d", interval="15m", hours=12, latest_price=None):
        """
        Calculate trend using linear regression slope on price history.
        
        Args:
            period: Time period for history (default: "1d" for 1 day)
            interval: Data interval (default: "15m" for 15 minutes)
            hours: Optional lookback in hours (default 12). Intraday warmup is 2h
                unless hours is in (0, 2), in which case warmup equals that lookback
                so calc_trend(hours=1) can run at 10:30 ET.
            latest_price: Optional latest quote to replace most recent close before regression
        
        Returns:
            Decimal: normalized slope value (positive = uptrend, negative = downtrend, ~0 = sideways) or None if calculation fails or markets closed
        """
        import numpy as np
        from sklearn.linear_model import LinearRegression
        import pytz
        from datetime import datetime

        logger = logging.getLogger(__name__)

        try:
            if not self.price or self.price == 0:
                return None

            # Only check market hours for intraday periods (short periods with minute intervals)
            # For longer periods (e.g., 5d, 1mo, 1y), use historical data regardless of market status
            is_intraday = False
            if period in ["1d", "5d"] and interval in ["1m", "2m", "5m", "15m", "30m", "60m", "90m"]:
                is_intraday = True
            
            if is_intraday:
                # Check if markets are open or recently opened
                et = pytz.timezone('US/Eastern')
                now_et = datetime.now(et)
                
                # Check if it's a weekday (Monday=0, Sunday=6)
                if now_et.weekday() >= 5:  # Saturday or Sunday
                    logger.debug(f"Markets closed: weekend for {self.symbol}")
                    return None
                
                # Market hours: 9:30 AM - 4:00 PM ET
                market_open = now_et.replace(hour=9, minute=30, second=0, microsecond=0)
                market_close = now_et.replace(hour=16, minute=0, second=0, microsecond=0)
                
                # If before market open or after market close, return None
                if now_et.time() < market_open.time() or now_et.time() >= market_close.time():
                    logger.debug(f"Markets closed: outside trading hours for {self.symbol}")
                    return None
                
                # Need enough tape for the lookback. Default / hours>=2 wait 2h
                # so 15m OLS is stable. hours=1 (Rocket 10:30) waits 1h only.
                hours_since_open = (now_et - market_open).total_seconds() / 3600
                warmup_hours = 2.0
                if hours is not None:
                    try:
                        lookback = float(hours)
                    except (TypeError, ValueError):
                        lookback = 2.0
                    if 0 < lookback < 2:
                        warmup_hours = lookback
                if hours_since_open < warmup_hours:
                    logger.debug(
                        "Market recently opened (<%sh) for %s",
                        warmup_hours,
                        self.symbol,
                    )
                    return None

            ticker = yf.Ticker(self.symbol)
            hist = ticker.history(period=period, interval=interval)

            if hist.empty or 'Close' not in hist.columns:
                logger.warning(f"No history data for {self.symbol}")
                return None

            # For intraday, check if the last data point is recent (within last 30 minutes)
            if is_intraday and not hist.index.empty:
                et = pytz.timezone('US/Eastern')
                now_et = datetime.now(et)
                last_timestamp = hist.index[-1]
                # Convert to ET if needed
                if last_timestamp.tzinfo is None:
                    last_timestamp = pytz.UTC.localize(last_timestamp)
                last_timestamp_et = last_timestamp.astimezone(et)
                minutes_since_last = (now_et - last_timestamp_et).total_seconds() / 60
                
                if minutes_since_last > 30:
                    logger.debug(f"Data too stale ({minutes_since_last:.1f} minutes old) for {self.symbol}")
                    return None

            # If hours specified, slice to last N hours
            if hours is not None:
                # Calculate number of intervals for N hours
                # Parse interval (e.g., "15m", "30m", "60m", "1h")
                interval_str = interval.lower()
                if 'h' in interval_str:
                    interval_minutes = int(interval_str.replace('h', '')) * 60
                elif 'm' in interval_str:
                    interval_minutes = int(interval_str.replace('m', ''))
                else:
                    interval_minutes = 60  # Default to 60 minutes if unclear
                
                intervals_per_hour = 60 / interval_minutes
                num_intervals = int(hours * intervals_per_hour)
                
                if len(hist) > num_intervals:
                    hist = hist.tail(num_intervals)

            # Get price array
            prices = hist['Close'].astype(float).values

            # Optionally replace the most recent close with the freshest app quote.
            if latest_price is not None and len(prices) > 0:
                try:
                    latest = float(latest_price)
                    if latest > 0:
                        prices[-1] = latest
                except (TypeError, ValueError):
                    pass

            if len(prices) < 2:
                logger.warning(f"Not enough data points for {self.symbol}")
                return None

            # Create x values (time indices: 0, 1, 2, ...)
            y = np.array(prices)
            x = np.arange(len(prices)).reshape(-1, 1)

            # Fit linear regression
            model = LinearRegression().fit(x, y)
            slope = model.coef_[0]

            # Normalize by average price
            avg_price = y.mean()
            normalized_slope = (slope / avg_price) * 100

            return Decimal(str(normalized_slope))

        except Exception as e:
            logger.warning(f"Could not calculate trend for {self.symbol}: {e}")
            return None

    def is_trending(self, lookback_days=5, volume_threshold_pct=0.2, min_volume=100000):
        """
        Check if stock is still trending based on trading volume.
        
        Args:
            lookback_days: Number of days to look back for average volume (default: 5)
            volume_threshold_pct: Current volume must be at least this % of average (default: 0.2 = 20%)
            min_volume: Absolute minimum volume threshold in shares (default: 100000)
        
        Returns:
            bool: True if stock is trending (high volume), False if not trending (low volume), None if can't determine
        """
        import yfinance as yf
        
        logger = logging.getLogger(__name__)
        
        try:
            if not self.price or self.price == 0:
                return None
            
            ticker = yf.Ticker(self.symbol)
            # Get last (lookback_days + 2) days to have enough data
            hist = ticker.history(period=f"{lookback_days + 2}d", interval="1d")
            
            if hist.empty or 'Volume' not in hist.columns or len(hist) < 2:
                logger.debug(f"Not enough volume data for {self.symbol}")
                return None
            
            # Get current day's volume (last row)
            current_volume = hist['Volume'].iloc[-1]
            
            # Calculate average volume over last N days (excluding current day)
            # Use last lookback_days rows, or all available if fewer
            available_days = min(lookback_days, len(hist) - 1)
            if available_days < 1:
                return None
            
            avg_volume = hist['Volume'].iloc[-(available_days + 1):-1].mean()
            
            if avg_volume <= 0:
                return None
            
            # Stock is "not trending" if current volume is very low
            # Threshold: less than volume_threshold_pct of recent average, or below absolute minimum
            volume_threshold = avg_volume * volume_threshold_pct
            absolute_threshold = max(volume_threshold, min_volume)
            
            is_trending = current_volume >= absolute_threshold
            
            return is_trending
            
        except Exception as e:
            logger.warning(f"Could not check trending status for {self.symbol}: {e}")
            return None

    @staticmethod
    def peaked_min_exit_pct(min_peak_gain_pct) -> float:
        """True min profit at PEAKED sell: min_peak / 2 (SI only stores giveback + min_peak)."""
        return float(min_peak_gain_pct) / 2.0

    def downturned(
        self,
        since_date,
        buy_price,
        giveback_pct=33.0,
        min_peak_gain_pct=5.0,
        min_exit_pct=None,
    ):
        """
        True if current gain has given back giveback_pct of peak gain since since_date.

        Example:
            buy=100, peak=112 (+12%), current=108 (+8%) -> giveback = 33.3%.
            Triggers when giveback_pct <= 33.3 and peak_gain >= min_peak_gain_pct.

        Args:
            since_date: datetime or date - start of window (e.g. discovery.created).
            buy_price: Decimal/float - cost basis anchor.
            giveback_pct: float - percent of peak gain allowed to be given back.
            min_peak_gain_pct: float - activate trailing only after this peak gain.
            min_exit_pct: float|None - min current gain %% vs buy at sell.
                None → still green only (>0). Pass Stock.peaked_min_exit_pct(min_peak)
                for the default min_peak/2 floor (arm high, exit floor lower).
        """
        logger = logging.getLogger(__name__)

        try:
            buy = float(buy_price) if buy_price is not None else 0.0
            if buy <= 0:
                return False

            peak = self.peak_since(since_date)
            if peak is None or peak <= 0:
                return False

            current = float(self.price) if self.price is not None and self.price > 0 else None
            if current is None:
                return False

            current_gain_pct = ((current - buy) / buy) * 100.0
            # First check: true min profit at exit (backtest --peaked-min-exit).
            if min_exit_pct is not None:
                if current_gain_pct < float(min_exit_pct):
                    return False
            elif current_gain_pct <= 0:
                # PEAKED protects gains; do not sell at/below break-even.
                return False

            peak_gain_pct = ((peak - buy) / buy) * 100.0
            if peak_gain_pct < float(min_peak_gain_pct):
                return False
            if peak_gain_pct <= 0:
                return False

            giveback_ratio = (peak_gain_pct - current_gain_pct) / peak_gain_pct

            return giveback_ratio >= (float(giveback_pct) / 100.0)

        except Exception as e:
            logger.warning(f"Error checking profit downturn for {self.symbol}: {e}")
            return False

    def peak_since(self, since_date):
        """
        Maximum high since since_date (anchor), aligned with downturned().

        - Full trading days strictly after the anchor calendar day use daily highs.
        - On the anchor calendar day, only hourly bars whose start time is >= anchor
          (US/Eastern) contribute — so pre-discovery / pre-anchor session spikes do not
          inflate the peak when since_date is a datetime.
        - For a date-only anchor (no time), anchor is start of that calendar day in ET,
          matching prior daily-bar coverage for that day.
        - When the anchor day is before today, today's segment uses the full session so far.

        Returns:
            float or None: Peak price since since_date, or None if unavailable.
        """
        import yfinance as yf
        import pytz

        logger = logging.getLogger(__name__)

        try:
            et = pytz.timezone("US/Eastern")
            today_et = timezone.now().astimezone(et).date()

            if isinstance(since_date, dt_class):
                dt = since_date
                if timezone.is_naive(dt):
                    dt = timezone.make_aware(dt, timezone.utc)
                anchor_et = dt.astimezone(et)
            elif isinstance(since_date, date_class):
                anchor_et = et.localize(dt_class.combine(since_date, time_class.min))
            else:
                return None

            anchor_date = anchor_et.date()
            ticker = yf.Ticker(self.symbol)

            days_span = max((today_et - anchor_date).days + 5, 5)
            period = f"{days_span}d"

            # Full sessions strictly between anchor day and today (exclude anchor and today)
            hist_daily = ticker.history(period=period, interval="1d")
            peak_middle = None
            if not hist_daily.empty and "High" in hist_daily.columns:
                mask = (hist_daily.index.date > anchor_date) & (hist_daily.index.date < today_et)
                mid = hist_daily[mask]
                if not mid.empty:
                    peak_middle = float(mid["High"].max())

            hist_intraday = ticker.history(period=period, interval="1h")
            if hist_intraday.empty or "High" not in hist_intraday.columns:
                return peak_middle

            def bar_start_et(ts):
                if getattr(ts, "tzinfo", None):
                    return ts.astimezone(et)
                py = ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts
                return et.localize(py)

            # Anchor calendar day: highs only from bars starting at or after anchor_et
            highs_anchor = []
            for ts in hist_intraday.index:
                t_et = bar_start_et(ts)
                if t_et.date() != anchor_date:
                    continue
                if t_et >= anchor_et:
                    highs_anchor.append(float(hist_intraday.loc[ts, "High"]))
            anchor_peak = max(highs_anchor) if highs_anchor else None

            # Today (full session): only when anchor is before today's date
            today_full = None
            if anchor_date < today_et:
                highs_today = []
                for ts in hist_intraday.index:
                    t_et = bar_start_et(ts)
                    if t_et.date() == today_et:
                        highs_today.append(float(hist_intraday.loc[ts, "High"]))
                if highs_today:
                    today_full = max(highs_today)

            candidates = [p for p in (peak_middle, anchor_peak, today_full) if p is not None and p > 0]
            return max(candidates) if candidates else None

        except Exception as e:
            logger.warning(f"Error getting peak for {self.symbol}: {e}")
            return None

    def upturned(self):
        """
        Check if stock is showing upturn signals (higher close AND higher low vs previous day).

        Returns:
            bool: True if upturn detected (higher close AND higher low), False if not, None if can't determine
        """
        import yfinance as yf

        logger = logging.getLogger(__name__)

        try:
            ticker = yf.Ticker(self.symbol)
            hist = ticker.history(period="5d", interval="1d")

            if hist.empty or len(hist) < 2:
                return False

            # Get previous day's close and low (second to last row)
            prev_close = float(hist['Close'].iloc[-2])
            prev_low = float(hist['Low'].iloc[-2])

            # Get current day's close and low (last row)
            today_close = float(hist['Close'].iloc[-1])
            today_low = float(hist['Low'].iloc[-1])

            # Upturn: higher close AND higher low (buyer momentum)
            return (today_close > prev_close) and (today_low > prev_low)

        except Exception as e:
            logger.warning(f"Error checking upturn for {self.symbol}: {e}")
            return False

    def refresh(self):

        logger = logging.getLogger(__name__)

        try:
            ticker = yf.Ticker(self.symbol)
            info = ticker.fast_info
            price = info.get('lastPrice') or info.get('regularMarketPrice')
            prev_close = (
                info.get('regularMarketPreviousClose')
                or info.get('previousClose')
            )

            # Update price
            if price:
                self.price = Decimal(str(price))
            if prev_close:
                try:
                    prev = Decimal(str(prev_close))
                    if prev > 0:
                        self.previous_close = prev
                except Exception:
                    pass

            self.save()

        except Exception as e:
            logger.warning(f"Could not auto-update {self.symbol}: {e}")

        return self


# Users stock holdingß
class Holding(models.Model):
    user = models.ForeignKey(User, on_delete=models.DO_NOTHING)
    fund = models.ForeignKey(Profile, null=True, blank=True, on_delete=models.DO_NOTHING)
    stock = models.ForeignKey(Stock, on_delete=models.DO_NOTHING)
    discovery = models.ForeignKey('Discovery', null=True, blank=True, on_delete=models.DO_NOTHING)
    shares = models.IntegerField(default=0)
    average_price = models.DecimalField(max_digits=10, decimal_places=2, default=0.0)
    tranches = models.PositiveIntegerField(
        default=0,
        help_text="Number of buys on this open position (initial=1; each rebuy increments).",
    )
    created = models.DateTimeField(auto_now_add=True, null=True, blank=True)  # When holding was first created (backfilled from first BUY trade)


class Watchlist(models.Model):
    STATUS_CHOICES = [
        ('Pending', 'Pending'),
        ('Executed', 'Executed'),
        ('Excluded', 'Excluded'),
    ]

    created = models.DateTimeField(auto_now_add=True)
    advisor = models.ForeignKey(Advisor, on_delete=models.DO_NOTHING)
    stock = models.ForeignKey(Stock, on_delete=models.DO_NOTHING)
    price = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)  # NEW
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='Pending')
    meta = models.JSONField(default=dict, null=True, blank=True)
    explanation = models.CharField(max_length=500)
    days = models.IntegerField()


# Stock health check
class Health(models.Model):
    stock = models.ForeignKey(Stock, on_delete=models.CASCADE, related_name='health')
    sa = models.ForeignKey('SmartAnalysis', on_delete=models.DO_NOTHING)
    created = models.DateTimeField(auto_now_add=True)
    score = models.DecimalField(max_digits=5, decimal_places=1)
    meta = models.JSONField(default=dict)

    class Meta:
        verbose_name_plural = "Health"
        indexes = [
            models.Index(fields=['stock', '-created']),
            models.Index(fields=['-created']),
        ]

    def __str__(self):
        return f"{self.stock.symbol} - Health: {self.score}"


class Assessment(models.Model):
    """Health v2 snapshot: six component scores and composite (0–100)."""

    stock = models.ForeignKey(Stock, on_delete=models.CASCADE, related_name='assessments')
    created = models.DateTimeField(auto_now_add=True)

    financial = models.DecimalField(max_digits=5, decimal_places=1, null=True, blank=True)
    valuation = models.DecimalField(max_digits=5, decimal_places=1, null=True, blank=True)
    intrinsic = models.DecimalField(max_digits=5, decimal_places=1, null=True, blank=True)
    price = models.DecimalField(max_digits=5, decimal_places=1, null=True, blank=True)
    consensus = models.DecimalField(max_digits=5, decimal_places=1, null=True, blank=True)
    sector = models.DecimalField(max_digits=5, decimal_places=1, null=True, blank=True)

    score = models.DecimalField(
        max_digits=5,
        decimal_places=1,
        null=True,
        blank=True,
        help_text="Weighted v2 composite (0–100) from component scores.",
    )

    # SO axes snapshot at assessment time (no live yfinance on read).
    stability = models.DecimalField(max_digits=5, decimal_places=1, null=True, blank=True)
    opportunity = models.DecimalField(max_digits=5, decimal_places=1, null=True, blank=True)
    stab_debt_to_equity = models.DecimalField(max_digits=5, decimal_places=1, null=True, blank=True)
    stab_fcf_margin = models.DecimalField(max_digits=5, decimal_places=1, null=True, blank=True)
    stab_operating_margin = models.DecimalField(max_digits=5, decimal_places=1, null=True, blank=True)
    stab_durability = models.DecimalField(max_digits=5, decimal_places=1, null=True, blank=True)
    opp_fin_growth = models.DecimalField(max_digits=5, decimal_places=1, null=True, blank=True)
    opp_price_blend = models.DecimalField(
        max_digits=5,
        decimal_places=1,
        null=True,
        blank=True,
        help_text="Price score used in opportunity blend (after distress cap).",
    )
    opp_valuation_blend = models.DecimalField(
        max_digits=5,
        decimal_places=1,
        null=True,
        blank=True,
        help_text="Valuation score used in opportunity blend (after distress cap).",
    )

    class Meta:
        indexes = [
            models.Index(fields=['stock', '-created']),
        ]

    def __str__(self):
        return f"{self.stock.symbol} — assessment @ {self.created}"


# Smart analysis session
class SmartAnalysis(models.Model):
    started = models.DateTimeField(auto_now_add=True)
    username = models.CharField(max_length=150)
    duration = models.DurationField(default=timedelta)


#   Advisor suggested stock
class Discovery(models.Model):
    sa = models.ForeignKey(SmartAnalysis, on_delete=models.DO_NOTHING)
    stock = models.ForeignKey(Stock, on_delete=models.DO_NOTHING)
    price = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    advisor = models.ForeignKey(Advisor, on_delete=models.DO_NOTHING)
    health = models.ForeignKey(Health, null=True, blank=True, on_delete=models.SET_NULL)
    assessment = models.ForeignKey(Assessment, null=True, blank=True, on_delete=models.SET_NULL)
    created = models.DateTimeField(auto_now_add=True)
    weight = models.DecimalField(max_digits=5, decimal_places=2, default=1.0)
    explanation = models.TextField()
    meta = models.JSONField(default=dict, null=True, blank=True)

class SellInstruction(models.Model):
    choices = [
        ("STOP_PRICE", "Stop Loss (Price)"),
        ("TARGET_PRICE", "Target Price (Price)"),
        ("STOP_PERCENTAGE", "Stop Loss (Percentage)"),
        ("TARGET_PERCENTAGE", "Target Price (Percentage)"),
        ("TARGET_INTRADAY", "Target Intraday"),
        ("AFTER_DAYS", "After Days (in profit)"),
        ("DESCENDING_TREND", 'Descending trend'),
        ("END_WEEK", "End of current week"),
        ("END_DAY", "End of current day"),
        ("NOT_TRENDING", "No longer trending (low volume)"),
        ("TARGET_DIMINISHING", "Target Price (Diminishing)"),
        ("STOP_AUGMENTING", "Stop Loss (Augmenting)"),
        ("PERCENTAGE_DIMINISHING", "Target Price (Percentage diminishing)"),
        ("PERCENTAGE_AUGMENTING", "Stop Loss (Percentage augmenting)"),
        ("PROFIT_TARGET", "Target Profit (Fixed Dollar Amount"),
        ("PROFIT_CASH", "Take profit at dollar P&L"),
        ("PERCENTAGE_REBUY", "Loss - will gamble a Rebuy"),
        ("PERCENTAGE_DOUBLE", "Loss - double share count"),
        ("TOPUP", "Top up to a percentage of the fund"),
        ("PROFIT_FLAT", "Price flatlined"),
        ("PEAKED", "Sell when down X% from peak since purchase"),
        ("TPEAKED", "Sell one tranche when down X% from peak"),
    ]

    discovery = models.ForeignKey(Discovery, on_delete=models.DO_NOTHING)
    instruction = models.CharField(max_length=25, choices=choices)
    value = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)  # Keep temporarily, can be removed later
    value1 = models.DecimalField(max_digits=14, decimal_places=6, null=True, blank=True, help_text='Primary value (price, percentage, days, threshold, etc.)')
    value2 = models.DecimalField(max_digits=14, decimal_places=6, null=True, blank=True, help_text='Secondary value (e.g., max_days for diminishing/augmenting instructions)')


# Recommendation for advisors
class Recommendation(models.Model):

    sa = models.ForeignKey(SmartAnalysis, on_delete=models.DO_NOTHING)
    stock = models.ForeignKey(Stock, on_delete=models.DO_NOTHING)
    advisor = models.ForeignKey(Advisor, on_delete=models.DO_NOTHING)
    confidence = models.DecimalField(max_digits=3, decimal_places=2)
    created = models.DateTimeField(default=timezone.now)
    explanation = models.CharField(max_length=500)


# Stock consensus
class Consensus(models.Model):
    sa = models.ForeignKey(SmartAnalysis, on_delete=models.DO_NOTHING)
    stock = models.ForeignKey(Stock, on_delete=models.DO_NOTHING)
    recommendations = models.IntegerField()
    avg_confidence = models.DecimalField(max_digits=4, decimal_places=2)
    tot_confidence = models.DecimalField(max_digits=5, decimal_places=2)


class Trade(models.Model):
    ACTION = [
        ('BUY', 'Suggest buy'),
        ('SELL', 'Suggest sell')
    ]

    sa = models.ForeignKey(SmartAnalysis, on_delete=models.DO_NOTHING)
    user = models.ForeignKey(User, on_delete=models.DO_NOTHING)
    fund = models.ForeignKey(Profile, null=True, blank=True, on_delete=models.DO_NOTHING)
    stock = models.ForeignKey(Stock, on_delete=models.DO_NOTHING)
    discovery = models.ForeignKey('Discovery', null=True, blank=True, on_delete=models.DO_NOTHING)
    created = models.DateTimeField(auto_now_add=True)
    action = models.CharField(max_length=20, choices=ACTION)
    price = models.DecimalField(max_digits=10, decimal_places=2)
    shares = models.IntegerField()
    cost = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True,
                                help_text="Average cost basis at time of SELL (for P&L calculation)")
    explanation = models.CharField(max_length=256, null=True, blank=True)


class PushDevice(models.Model):
    """FCM / provider registration tokens; multiple devices per user."""

    class Platform(models.TextChoices):
        IOS = 'ios', 'iOS'
        ANDROID = 'android', 'Android'

    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='push_devices')
    token = models.CharField(
        max_length=512,
        unique=True,
        db_index=True,
        help_text='Provider registration token; globally unique.',
    )
    platform = models.CharField(max_length=16, choices=Platform.choices)
    environment = models.CharField(
        max_length=16,
        blank=True,
        default='',
        help_text='Optional: sandbox vs production for native APNS routing.',
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        indexes = [
            models.Index(fields=['user', 'updated_at']),
        ]

    def __str__(self) -> str:
        suffix = self.token[-12:] if len(self.token) > 12 else self.token
        return f'{self.user_id} {self.platform} …{suffix}'


class Snapshot(models.Model):
    """Daily snapshot of user's portfolio (cash + holdings value)"""
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    fund = models.ForeignKey(Profile, null=True, blank=True, on_delete=models.DO_NOTHING)
    created = models.DateTimeField(auto_now_add=True)
    date = models.DateField()  # For easy daily filtering
    cash_value = models.DecimalField(max_digits=10, decimal_places=2)
    holdings_value = models.DecimalField(max_digits=10, decimal_places=2)
    trade_cumulative = models.DecimalField(max_digits=10, decimal_places=2, default=Decimal('0'))
    trade_daily = models.DecimalField(max_digits=10, decimal_places=2, default=Decimal('0'))
    
    class Meta:
        # One snapshot per fund per day (funds are the portfolio scope; user is denormalized).
        unique_together = [['fund', 'date']]
        indexes = [
            models.Index(fields=['user', '-date']),
        ]

