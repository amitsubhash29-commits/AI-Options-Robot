import unittest

from robot import CodespaceSelfImprovingRobot


class MomentumFilterTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
