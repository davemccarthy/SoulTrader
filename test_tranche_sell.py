#!/usr/bin/env python3
"""Dollar-tranche sell sizing: one average_spend slice, always leave a share."""

from __future__ import annotations

import os
import unittest
from decimal import Decimal

import django

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")
django.setup()

from core.services.execution import tranche_sell_plan


class TrancheSellPlanTests(unittest.TestCase):
    def test_full_tranche_drops_the_count_by_one(self):
        # $4,000 at $100 is 40 shares. 100 held, 3 tranches → sell 40, 2 left.
        self.assertEqual(tranche_sell_plan(100, 3, 100, 4000), (40, 2))

    def test_last_counted_tranche_can_leave_a_profit_residual(self):
        # One tranche, book bigger than $4,000. Sell $4,000 and zero the count.
        self.assertEqual(tranche_sell_plan(50, 1, 100, 4000), (40, 0))

    def test_undersized_book_sells_down_to_one_share(self):
        # $4,000 wants 40 shares; only 10 are held. Leave 1, count goes to 0.
        self.assertEqual(tranche_sell_plan(10, 5, 100, 4000), (9, 0))

    def test_stub_share_is_not_sold(self):
        self.assertIsNone(tranche_sell_plan(1, 1, 100, 4000))

    def test_zero_count_keeps_profit_shares(self):
        self.assertIsNone(tranche_sell_plan(50, 0, 100, 4000))

    def test_price_above_the_tranche_sells_nothing(self):
        # One share costs more than the $4,000 tranche.
        self.assertIsNone(tranche_sell_plan(10, 2, 5000, 4000))

    def test_decimal_price_uses_whole_shares(self):
        # $4,000 / $117.48 = 34.04 → 34 shares.
        sell, left = tranche_sell_plan(85, 2, Decimal("117.48"), Decimal("4000"))
        self.assertEqual(sell, 34)
        self.assertEqual(left, 1)


if __name__ == "__main__":
    unittest.main()
