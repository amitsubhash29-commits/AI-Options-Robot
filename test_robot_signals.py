import unittest

from robot import CodespaceSelfImprovingRobot


class MomentumFilterTests(unittest.TestCase):
    def test_trend_filters_use_reduced_adx_thresholds(self):
        metrics = {
            "fifteen_minute_close": 106.0,
            "fifteen_minute_ema20": 105.0,
            "fifteen_minute_ema50": 100.0,
            "fifteen_minute_adx": 14.0,
            "five_minute_close": 102.0,
            "five_minute_ema20": 100.0,
            "five_minute_fast_ema": 102.0,
            "five_minute_slow_ema": 101.0,
            "five_minute_adx": 16.0,
            "minute_close": 103.0,
            "previous_minute_close": 102.0,
            "minute_ema9": 102.5,
            "minute_fast_ema": 102.5,
            "minute_slow_ema": 102.0,
            "rsi": 55.0,
        }

        filters = CodespaceSelfImprovingRobot._momentum_filters("CE", metrics)
        self.assertEqual(True, filters["15m"])
        self.assertEqual(True, filters["5m"])

        metrics["fifteen_minute_adx"] = 13.9
        metrics["five_minute_adx"] = 15.9
        filters = CodespaceSelfImprovingRobot._momentum_filters("CE", metrics)
        self.assertEqual(False, filters["15m"])
        self.assertEqual(False, filters["5m"])

    def test_downtrend_accepts_momentum_below_old_rsi_floor(self):
        metrics = {
            "fifteen_minute_close": 95.0,
            "fifteen_minute_ema20": 100.0,
            "fifteen_minute_ema50": 105.0,
            "fifteen_minute_adx": 30.0,
            "five_minute_close": 98.0,
            "five_minute_ema20": 100.0,
            "five_minute_fast_ema": 97.0,
            "five_minute_slow_ema": 99.0,
            "five_minute_adx": 30.0,
            "minute_close": 96.0,
            "previous_minute_close": 97.0,
            "minute_ema9": 97.0,
            "minute_fast_ema": 96.5,
            "minute_slow_ema": 97.5,
            "rsi": 38.0,
        }

        self.assertEqual(
            {"15m": True, "5m": True, "1m": True},
            CodespaceSelfImprovingRobot._momentum_filters("PE", metrics),
        )

    def test_downtrend_is_rejected_if_higher_timeframe_bias_breaks(self):
        metrics = {
            "fifteen_minute_close": 101.0,
            "fifteen_minute_ema20": 100.0,
            "fifteen_minute_ema50": 105.0,
            "fifteen_minute_adx": 30.0,
            "five_minute_close": 98.0,
            "five_minute_ema20": 100.0,
            "five_minute_fast_ema": 97.0,
            "five_minute_slow_ema": 99.0,
            "five_minute_adx": 30.0,
            "minute_close": 96.0,
            "previous_minute_close": 97.0,
            "minute_ema9": 97.0,
            "minute_fast_ema": 96.5,
            "minute_slow_ema": 97.5,
            "rsi": 38.0,
        }

        self.assertEqual(
            {"15m": False, "5m": True, "1m": True},
            CodespaceSelfImprovingRobot._momentum_filters("PE", metrics),
        )

    def test_uptrend_requires_positive_one_minute_momentum(self):
        metrics = {
            "fifteen_minute_close": 106.0,
            "fifteen_minute_ema20": 105.0,
            "fifteen_minute_ema50": 100.0,
            "fifteen_minute_adx": 25.0,
            "five_minute_close": 102.0,
            "five_minute_ema20": 100.0,
            "five_minute_fast_ema": 102.0,
            "five_minute_slow_ema": 101.0,
            "five_minute_adx": 27.0,
            "minute_close": 103.0,
            "previous_minute_close": 102.0,
            "minute_ema9": 102.5,
            "minute_fast_ema": 102.5,
            "minute_slow_ema": 102.0,
            "rsi": 55.0,
        }

        self.assertEqual(
            {"15m": True, "5m": True, "1m": True},
            CodespaceSelfImprovingRobot._momentum_filters("CE", metrics),
        )
        metrics["minute_close"] = 101.0
        self.assertFalse(
            CodespaceSelfImprovingRobot._momentum_filters("CE", metrics)["1m"]
        )

    def test_confirmations_advance_once_per_distinct_minute_candle(self):
        indices = {"NIFTY": {}}
        candidate = {"index": "NIFTY", "option_type": "PE", "candle": "09:30"}
        counts, candles = CodespaceSelfImprovingRobot._advance_confirmation_counts(
            indices, [candidate], {}, {}
        )
        self.assertEqual(1, counts["NIFTY_PE"])

        counts, candles = CodespaceSelfImprovingRobot._advance_confirmation_counts(
            indices, [candidate], counts, candles
        )
        self.assertEqual(1, counts["NIFTY_PE"])

        candidate["candle"] = "09:31"
        counts, candles = CodespaceSelfImprovingRobot._advance_confirmation_counts(
            indices, [candidate], counts, candles
        )
        self.assertEqual(2, counts["NIFTY_PE"])

        counts, candles = CodespaceSelfImprovingRobot._advance_confirmation_counts(
            indices, [], counts, candles
        )
        self.assertEqual(0, counts["NIFTY_PE"])
        self.assertEqual({}, candles)


class TrialRiskTests(unittest.TestCase):
    def setUp(self):
        self.robot = object.__new__(CodespaceSelfImprovingRobot)
        self.robot.execution_quantities = {
            "NIFTY": 65,
            "BANKNIFTY": 30,
            "SENSEX": 20,
        }
        self.robot.daily_target = 3000.0
        self.robot.daily_max_loss = 2000.0
        self.robot.minimum_daily_loss_buffer = 500.0

    def test_all_conviction_tiers_are_limited_to_one_lot(self):
        candidates = [
            (
                {"index": "BANKNIFTY", "score": 5.0, "five_minute_adx": 20.0},
                "TIER_1_STANDARD",
            ),
            (
                {"index": "BANKNIFTY", "score": 5.8, "five_minute_adx": 30.0},
                "TIER_2_HIGH",
            ),
            (
                {
                    "index": "BANKNIFTY",
                    "score": 6.8,
                    "five_minute_adx": 36.0,
                    "minute_ema_aligned": True,
                    "five_minute_ema_aligned": True,
                },
                "TIER_3_ULTRA",
            ),
        ]

        for candidate, expected_tier in candidates:
            with self.subTest(tier=expected_tier):
                quantity, lot_count, _, _, tier = self.robot._execution_profile(
                    candidate
                )
                self.assertEqual(1, lot_count)
                self.assertEqual(30, quantity)
                self.assertEqual(expected_tier, tier)

    def test_daily_profit_target_blocks_new_entries(self):
        self.assertFalse(self.robot._daily_limits_allow_entry(3000.0))

    def test_stop_risk_over_remaining_daily_loss_room_is_rejected(self):
        self.assertFalse(
            self.robot._daily_limits_allow_entry(-1000.0, estimated_stop_loss=1000.01)
        )
        self.assertTrue(
            self.robot._daily_limits_allow_entry(-1000.0, estimated_stop_loss=1000.0)
        )

    def test_minimum_loss_buffer_blocks_entries_near_daily_limit(self):
        self.assertFalse(self.robot._daily_limits_allow_entry(-1501.0))


if __name__ == "__main__":
    unittest.main()
