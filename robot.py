import os
import csv
import tempfile
from pathlib import Path
from math import isfinite
from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(".") / ".env")

import time
import json
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo
import pandas as pd
from kiteconnect import KiteConnect
from ta.trend import ADXIndicator, EMAIndicator
from ta.momentum import RSIIndicator
from ta.volatility import AverageTrueRange


class KiteReadError(RuntimeError):
    pass


class CodespaceSelfImprovingRobot:
    RISK_PROFILES = {
        "NIFTY": {
            "standard": (18.0, 9.0),
            "high": (15.0, 7.0),
            "ultra": (13.0, 5.5),
        },
        "BANKNIFTY": {
            "standard": (20.0, 10.0),
            "high": (16.0, 7.5),
            "ultra": (14.0, 6.0),
        },
        "SENSEX": {
            "standard": (22.0, 12.0),
            "high": (18.0, 8.5),
            "ultra": (15.0, 6.5),
        },
    }

    def __init__(self):
        self.API_KEY = os.environ.get("KITE_API_KEY")
        self.API_SECRET = os.environ.get("KITE_API_SECRET")
        self.ACCESS_TOKEN = os.getenv("KITE_ACCESS_TOKEN", "")
        self.trade_audit_filename = "trade_audit_log.csv"
        self.active_trade_state_filename = "active_trade_state.json"
        self.open_trade_audit = {}
        self._entry_in_progress = False
        self.active_symbol = None
        self.active_qty = 0
        self.active_entry_price = 0.0
        self.active_entry_side = None
        self.active_direction = None
        self.active_trade_target_pct = 0.0
        self.active_trade_stop_loss_pct = 0.0
        self.active_trade_peak_pct = 0.0
        self.active_lot_count = 0
        self.active_conviction_tier = None
        self.post_exit_cooldown_seconds = 180
        self.post_exit_cooldown_until = 0.0
        self.minimum_daily_loss_buffer = 1400.0
        self.confirmation_counts = {}

        self.start_capital = 200000.00
        self.capital = 200000.00
        self.daily_target = 10000.00
        self.daily_max_loss = 5500.00
        self.trade_target_pct = 16.0
        self.trade_stop_loss_pct = 8.0
        self.session_pnl = self._recover_session_pnl()

        self.kite = KiteConnect(api_key=self.API_KEY, timeout=20)
        self._authenticate()

        self.log_filename = "performance_log.json"
        self.execution_quantities = {
            "NIFTY": 65,
            "BANKNIFTY": 30,
            "SENSEX": 20,
        }
        self.indices = {
            "NIFTY": {
                "spot_exchange": "NSE",
                "spot_symbol": "NIFTY 50",
                "option_exchange": "NFO",
                "contract_name": "NIFTY",
                "strike_step": 50,
            },
            "BANKNIFTY": {
                "spot_exchange": "NSE",
                "spot_symbol": "NIFTY BANK",
                "option_exchange": "NFO",
                "contract_name": "BANKNIFTY",
                "strike_step": 100,
            },
            "SENSEX": {
                "spot_exchange": "BSE",
                "spot_symbol": "SENSEX",
                "option_exchange": "BFO",
                "contract_name": "SENSEX",
                "strike_step": 100,
            },
        }
        self.index_tokens = {}
        self.option_contracts = {}
        self.oi_snapshots = {name: {} for name in self.indices}
        self.candle_cache = {name: {} for name in self.indices}
        self.last_order_candle = {}
        
        # Initialize self-learning loop from yesterday's history
        self.run_self_analysis()
        self._recover_open_positions()

    def _recover_session_pnl(self):
        if not os.path.exists(self.trade_audit_filename):
            return 0.0

        today = datetime.now(ZoneInfo("Asia/Kolkata")).date().isoformat()
        session_pnl = 0.0
        with open(self.trade_audit_filename, "r", newline="") as audit_file:
            for row in csv.DictReader(audit_file):
                timestamp = row.get("timestamp_ist", "")
                if not timestamp or timestamp[:10] != today:
                    continue
                try:
                    gross_pnl = float(row.get("gross_pnl", ""))
                except (TypeError, ValueError):
                    continue
                if isfinite(gross_pnl):
                    session_pnl += gross_pnl
        return session_pnl

    def _recover_open_trade_audit(self):
        if not os.path.exists(self.trade_audit_filename):
            return {}

        today = datetime.now(ZoneInfo("Asia/Kolkata")).date().isoformat()
        open_trades = {}
        with open(self.trade_audit_filename, "r", newline="") as audit_file:
            for line_number, row in enumerate(csv.DictReader(audit_file), start=2):
                timestamp = row.get("timestamp_ist", "")
                if not timestamp or timestamp[:10] != today:
                    continue
                symbol = (row.get("symbol") or "").strip()
                side = (row.get("side") or "").strip().upper()
                try:
                    quantity = int(row.get("qty", ""))
                    fill_price = float(row.get("average_fill_price", ""))
                except (TypeError, ValueError) as exc:
                    raise RuntimeError(
                        f"Invalid trade audit quantity or fill price on line {line_number}."
                    ) from exc
                if (
                    not symbol
                    or side not in ("BUY", "SELL")
                    or quantity <= 0
                    or fill_price <= 0
                ):
                    raise RuntimeError(
                        f"Invalid trade audit position data on line {line_number}."
                    )

                remaining = quantity
                current = open_trades.get(symbol)
                while current and current["side"] != side and remaining:
                    matched = min(current["quantity"], remaining)
                    current["quantity"] -= matched
                    remaining -= matched
                    if current["quantity"] == 0:
                        del open_trades[symbol]
                        current = None
                if remaining:
                    current = open_trades.get(symbol)
                    if current:
                        combined = current["quantity"] + remaining
                        current["entry_price"] = (
                            current["entry_price"] * current["quantity"]
                            + fill_price * remaining
                        ) / combined
                        current["quantity"] = combined
                    else:
                        open_trades[symbol] = {
                            "side": side,
                            "direction": (row.get("direction") or "").strip(),
                            "entry_price": fill_price,
                            "quantity": remaining,
                            "lot_count": int(row.get("lot_count") or 1),
                            "conviction_tier": (
                                row.get("conviction_tier") or "TIER_1_STANDARD"
                            ).strip(),
                        }
        return open_trades

    def _profile_for_tier(self, index_name, conviction_tier):
        profile = {
            "TIER_1_STANDARD": "standard",
            "TIER_2_HIGH": "high",
            "TIER_3_ULTRA": "ultra",
        }.get(conviction_tier, "standard")
        try:
            return self.RISK_PROFILES[index_name][profile]
        except KeyError as exc:
            raise RuntimeError(
                f"Cannot restore risk profile for index {index_name}."
            ) from exc

    def _persist_active_trade_state(self):
        if not self.active_symbol or self.active_qty <= 0:
            try:
                os.unlink(self.active_trade_state_filename)
            except FileNotFoundError:
                pass
            return

        state = {
            "date": datetime.now(ZoneInfo("Asia/Kolkata")).date().isoformat(),
            "symbol": self.active_symbol,
            "quantity": self.active_qty,
            "entry_price": self.active_entry_price,
            "entry_side": self.active_entry_side,
            "direction": self.active_direction,
            "lot_count": self.active_lot_count,
            "conviction_tier": self.active_conviction_tier,
            "target_pct": self.active_trade_target_pct,
            "stop_loss_pct": self.active_trade_stop_loss_pct,
            "peak_pct": self.active_trade_peak_pct,
        }
        temp_name = None
        try:
            with tempfile.NamedTemporaryFile(
                "w",
                dir=Path(self.active_trade_state_filename).parent,
                delete=False,
            ) as temp_file:
                temp_name = temp_file.name
                json.dump(state, temp_file)
            os.replace(temp_name, self.active_trade_state_filename)
        finally:
            if temp_name and os.path.exists(temp_name):
                os.unlink(temp_name)

    def _recover_open_positions(self):
        audit_trades = self._recover_open_trade_audit()
        positions = self._kite_read("positions")
        open_mis = [
            position
            for position in positions.get("net", [])
            if position.get("product") == self.kite.PRODUCT_MIS
            and int(position.get("quantity") or 0) != 0
        ]
        broker_by_symbol = {
            position["tradingsymbol"]: position for position in open_mis
        }

        if len(audit_trades) > 1:
            symbols = ", ".join(sorted(audit_trades))
            raise RuntimeError(
                "Multiple unmatched audited positions are open; this bot can "
                f"only safely manage one active position: {symbols}."
            )
        for symbol, entry in audit_trades.items():
            position = broker_by_symbol.pop(symbol, None)
            if not position:
                raise RuntimeError(
                    f"Trade audit shows {symbol} open, but Kite has no matching MIS position."
                )
            quantity = int(position.get("quantity") or 0)
            expected_sign = 1 if entry["side"] == "BUY" else -1
            if quantity * expected_sign <= 0 or abs(quantity) != entry["quantity"]:
                raise RuntimeError(
                    f"Trade audit and Kite quantity/side disagree for {symbol}; "
                    "refusing to start with an unreconciled position."
                )

        if broker_by_symbol:
            symbols = ", ".join(sorted(broker_by_symbol))
            raise RuntimeError(
                "Open MIS positions have no matching unmatched entries in "
                f"today's trade audit ({symbols}); refusing to start."
            )

        if not audit_trades:
            try:
                os.unlink(self.active_trade_state_filename)
            except FileNotFoundError:
                pass
            return

        symbol, entry = next(iter(audit_trades.items()))
        index_name = next(
            (
                name
                for name, config in self.indices.items()
                if symbol.startswith(config["contract_name"])
            ),
            None,
        )
        if index_name is None:
            raise RuntimeError(
                f"Cannot identify the index for open option position {symbol}."
            )
        target_pct, stop_loss_pct = self._profile_for_tier(
            index_name, entry["conviction_tier"]
        )
        peak_pct = 0.0
        if os.path.exists(self.active_trade_state_filename):
            try:
                with open(self.active_trade_state_filename, "r") as state_file:
                    state = json.load(state_file)
            except (OSError, json.JSONDecodeError) as exc:
                raise RuntimeError(
                    "Could not read persisted active trade state."
                ) from exc
            if not isinstance(state, dict):
                raise RuntimeError("Persisted active trade state is not an object.")
            today = datetime.now(ZoneInfo("Asia/Kolkata")).date().isoformat()
            if state.get("date") == today and state.get("symbol") == symbol:
                try:
                    state_entry_price = float(state["entry_price"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise RuntimeError(
                        f"Persisted trade state is invalid for {symbol}."
                    ) from exc
                if (
                    state.get("quantity") != entry["quantity"]
                    or state.get("entry_side") != entry["side"]
                    or abs(state_entry_price - entry["entry_price"]) > 0.01
                ):
                    raise RuntimeError(
                        f"Persisted trade state disagrees with the audit for {symbol}."
                    )
                try:
                    target_pct = float(state["target_pct"])
                    stop_loss_pct = float(state["stop_loss_pct"])
                    peak_pct = float(state["peak_pct"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise RuntimeError(
                        f"Persisted risk state is invalid for {symbol}."
                    ) from exc
                if (
                    not all(
                        isfinite(value)
                        for value in (target_pct, stop_loss_pct, peak_pct)
                    )
                    or target_pct <= 0
                    or stop_loss_pct <= 0
                    or peak_pct < 0
                ):
                    raise RuntimeError(
                        f"Persisted risk state is invalid for {symbol}."
                    )

        direction = entry["direction"]
        if direction not in ("CE", "PE"):
            direction = "CE" if symbol.endswith("CE") else "PE" if symbol.endswith("PE") else ""
        if not direction:
            raise RuntimeError(
                f"Cannot determine the option direction for open position {symbol}."
            )
        tier = entry["conviction_tier"]
        self.open_trade_audit = audit_trades
        self.active_symbol = symbol
        self.active_qty = entry["quantity"]
        self.active_entry_price = entry["entry_price"]
        self.active_entry_side = entry["side"]
        self.active_direction = direction
        self.active_lot_count = entry["lot_count"]
        self.active_conviction_tier = tier
        self.active_trade_target_pct = target_pct
        self.active_trade_stop_loss_pct = stop_loss_pct
        self.active_trade_peak_pct = peak_pct
        self.trade_target_pct = target_pct
        self.trade_stop_loss_pct = stop_loss_pct
        self._persist_active_trade_state()
        print(
            f"[RECOVERY] Restored {symbol} {self.active_entry_side} "
            f"x{self.active_qty}; {self.active_lot_count}-lot {tier}, "
            f"peak {self.active_trade_peak_pct:.1f}%."
        )

    def _authenticate(self):
        if self.API_KEY == "YOUR_API_KEY" or not self.API_KEY:
            raise ValueError("Set KITE_API_KEY before starting the bot.")
        if self.API_SECRET == "YOUR_API_SECRET" or not self.API_SECRET:
            raise ValueError("Set KITE_API_SECRET before starting the bot.")

        print(self.kite.login_url())
        request_token = input("Enter the request_token from the redirected URL: ").strip()
        if not request_token:
            raise ValueError("A Kite request token is required to start trading.")

        session = self.kite.generate_session(
            request_token, api_secret=self.API_SECRET
        )
        self.ACCESS_TOKEN = session["access_token"]
        self.kite.set_access_token(self.ACCESS_TOKEN)

    def _load_market_instruments(self):
        exchange_cache = {}
        for name, config in self.indices.items():
            spot_exchange = config["spot_exchange"]
            if spot_exchange not in exchange_cache:
                exchange_cache[spot_exchange] = self.kite.instruments(spot_exchange)
            spot = next(
                (
                    instrument
                    for instrument in exchange_cache[spot_exchange]
                    if instrument.get("tradingsymbol") == config["spot_symbol"]
                ),
                None,
            )
            if spot is None:
                raise RuntimeError(f"Could not find {name} on {spot_exchange}.")
            self.index_tokens[name] = spot["instrument_token"]

            option_exchange = config["option_exchange"]
            if option_exchange not in exchange_cache:
                exchange_cache[option_exchange] = self.kite.instruments(option_exchange)
            contracts = [
                instrument
                for instrument in exchange_cache[option_exchange]
                if instrument.get("name") == config["contract_name"]
                and instrument.get("instrument_type") in ("CE", "PE")
                and instrument.get("expiry") is not None
                and instrument["expiry"] >= date.today()
            ]
            if not contracts:
                raise RuntimeError(f"No active option contracts found for {name}.")
            nearest_expiry = min(instrument["expiry"] for instrument in contracts)
            self.option_contracts[name] = [
                instrument
                for instrument in contracts
                if instrument["expiry"] == nearest_expiry
            ]

    def _get_option_chain(self, name, spot_price):
        config = self.indices[name]
        strike_step = config["strike_step"]
        atm_strike = round(spot_price / strike_step) * strike_step
        contracts = [
            instrument
            for instrument in self.option_contracts[name]
            if abs(instrument["strike"] - atm_strike) <= 6 * strike_step
        ]
        if not contracts:
            return None

        quote_keys = [
            f"{config['option_exchange']}:{instrument['tradingsymbol']}"
            for instrument in contracts
        ]
        quotes = self.kite.quote(*quote_keys)
        previous = self.oi_snapshots[name]
        chain = {"CE": [], "PE": []}

        for instrument, quote_key in zip(contracts, quote_keys):
            quote = quotes.get(quote_key, {})
            row = {
                **instrument,
                "oi": float(quote.get("oi") or 0),
                "last_price": float(quote.get("last_price") or 0),
                "writing_delta": 0.0,
            }
            old_quote = previous.get(instrument["tradingsymbol"])
            if old_quote and row["oi"] > old_quote["oi"] and row["last_price"] <= old_quote["last_price"]:
                row["writing_delta"] = row["oi"] - old_quote["oi"]
            previous[instrument["tradingsymbol"]] = {
                "oi": row["oi"],
                "last_price": row["last_price"],
            }
            chain[instrument["instrument_type"]].append(row)

        chain["support"] = max(
            (row for row in chain["PE"] if row["strike"] < spot_price),
            key=lambda row: row["oi"],
            default=None,
        )
        chain["resistance"] = max(
            (row for row in chain["CE"] if row["strike"] > spot_price),
            key=lambda row: row["oi"],
            default=None,
        )
        chain["put_writing"] = max(
            (row["writing_delta"] for row in chain["PE"]), default=0.0
        )
        chain["call_writing"] = max(
            (row["writing_delta"] for row in chain["CE"]), default=0.0
        )
        chain["put_oi"] = max((row["oi"] for row in chain["PE"]), default=0.0)
        chain["call_oi"] = max((row["oi"] for row in chain["CE"]), default=0.0)
        return chain

    def _kite_read(self, method_name, *args, **kwargs):
        try:
            return getattr(self.kite, method_name)(*args, **kwargs)
        except Exception as exc:
            print(
                f"⚠️ Kite {method_name} request failed; retrying on the next cycle: {exc}"
            )
            raise KiteReadError(f"Kite {method_name} request failed.") from exc

    def _get_intraday_candles(self, name, interval, now_ist):
        cache = self.candle_cache[name].get(interval)
        today = now_ist.date()
        start = (now_ist - timedelta(days=10)).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        try:
            candles = self._kite_read(
                "historical_data",
                self.index_tokens[name],
                start,
                now_ist,
                interval=interval,
            )
        except KiteReadError:
            if cache and cache["date"] == today:
                print(f"[CANDLE CACHE] {name} {interval} using this session's cached candles.")
                return cache["candles"]
            print(
                f"[CANDLE CACHE] {name} {interval} has no same-session data; "
                "retrying next cycle."
            )
            return []

        if candles:
            candles = list(candles)
            self.candle_cache[name][interval] = {
                "date": today,
                "candles": candles,
            }
            return candles
        if cache and cache["date"] == today:
            print(f"[CANDLE CACHE] {name} {interval} response was empty; using cached candles.")
            return cache["candles"]
        return []

    @staticmethod
    def _calculate_indicators(candles):
        if len(candles) < 55:
            return None

        frame = pd.DataFrame(candles)
        close = frame["close"].astype(float)
        fast_ema = EMAIndicator(close, window=9).ema_indicator()
        slow_ema = EMAIndicator(close, window=21).ema_indicator()
        ema_20 = EMAIndicator(close, window=20).ema_indicator()
        trend_ema = EMAIndicator(close, window=50).ema_indicator()
        rsi = RSIIndicator(close, window=14).rsi()
        adx = ADXIndicator(
            frame["high"], frame["low"], close, window=14
        ).adx()
        atr = AverageTrueRange(
            frame["high"], frame["low"], close, window=14
        ).average_true_range()
        return {
            "candles": candles,
            "close": close,
            "fast_ema": fast_ema,
            "slow_ema": slow_ema,
            "ema_20": ema_20,
            "trend_ema": trend_ema,
            "bullish_cross": (
                fast_ema.iloc[-2] <= slow_ema.iloc[-2]
                and fast_ema.iloc[-1] > slow_ema.iloc[-1]
            ),
            "bearish_cross": (
                fast_ema.iloc[-2] >= slow_ema.iloc[-2]
                and fast_ema.iloc[-1] < slow_ema.iloc[-1]
            ),
            "rsi": float(rsi.iloc[-1]),
            "adx": float(adx.iloc[-1]),
            "atr": float(atr.iloc[-1]),
            "atr_percent": float(atr.iloc[-1]) / float(close.iloc[-1]),
            "last_close": float(close.iloc[-1]),
        }

    def _analyze_index(self, name):
        config = self.indices[name]
        now_ist = datetime.now(ZoneInfo("Asia/Kolkata"))
        minute_candles = self._get_intraday_candles(name, "minute", now_ist)
        five_minute_candles = self._get_intraday_candles(
            name, "5minute", now_ist
        )
        minute = self._calculate_indicators(minute_candles)
        five_minute = self._calculate_indicators(five_minute_candles)
        if minute is None or five_minute is None:
            print(
                f"[MARKET DATA] {name} waiting for 55 candles per timeframe "
                f"(1m={len(minute_candles)}, 5m={len(five_minute_candles)})."
            )
            return []

        current_rsi = minute["rsi"]
        atr_percent = minute["atr_percent"]
        quote_key = f"{config['spot_exchange']}:{config['spot_symbol']}"
        spot_price = float(self._kite_read("ltp", quote_key)[quote_key]["last_price"])
        print(
            f"[MARKET DATA] {name} spot={spot_price:.2f} "
            f"1m RSI={minute['rsi']:.1f} ADX={minute['adx']:.1f} "
            f"ATR%={minute['atr_percent']:.3%} | "
            f"5m RSI={five_minute['rsi']:.1f} ADX={five_minute['adx']:.1f} "
            f"ATR%={five_minute['atr_percent']:.3%} "
            f"EMA-cross 1m={'up' if minute['bullish_cross'] else 'down' if minute['bearish_cross'] else 'none'} "
            f"5m={'up' if five_minute['bullish_cross'] else 'down' if five_minute['bearish_cross'] else 'none'}"
        )
        five_minute_close = five_minute["last_close"]
        five_minute_ema20 = float(five_minute["ema_20"].iloc[-1])
        minute_ema9 = float(minute["fast_ema"].iloc[-1])
        minute_ema21 = float(minute["slow_ema"].iloc[-1])
        trend_filters = {
            "CE": (
                five_minute_close > five_minute_ema20
                and five_minute["adx"] >= 20.0
                and 48.0 <= current_rsi <= 72.0
                and minute["last_close"] > minute_ema9 > minute_ema21
            ),
            "PE": (
                five_minute_close < five_minute_ema20
                and five_minute["adx"] >= 20.0
                and 28.0 <= current_rsi <= 52.0
                and minute["last_close"] < minute_ema9 < minute_ema21
            ),
        }
        if not any(trend_filters.values()):
            return []

        chain = self._get_option_chain(name, spot_price)
        if chain is None:
            return []

        strength = min(
            abs(
                float(
                    minute["fast_ema"].iloc[-1]
                    - minute["slow_ema"].iloc[-1]
                )
            )
            / max(minute["atr"], 1.0),
            2.0,
        )
        momentum = min(abs(current_rsi - 50.0) / 20.0, 1.5)
        candidates = []
        for option_type, writing_key in (
            ("CE", "put_writing"),
            ("PE", "call_writing"),
        ):
            if not trend_filters[option_type]:
                continue
            oi_confirmation = 1.0 if chain[writing_key] > 0 else 0.0
            candidates.append(
                {
                    "index": name,
                    "mode": "LONG",
                    "option_type": option_type,
                    "score": 3.0 + strength + momentum + oi_confirmation,
                    "spot": spot_price,
                    "chain": chain,
                    "candle": minute_candles[-1]["date"],
                    "rsi": current_rsi,
                    "adx": minute["adx"],
                    "atr_percent": atr_percent,
                    "five_minute_adx": five_minute["adx"],
                    "five_minute_close": five_minute_close,
                    "five_minute_ema20": five_minute_ema20,
                    "minute_close": minute["last_close"],
                    "minute_ema9": minute_ema9,
                    "minute_ema21": minute_ema21,
                    "minute_ema_aligned": (
                        minute["fast_ema"].iloc[-1] > minute["slow_ema"].iloc[-1]
                        if option_type == "CE"
                        else minute["fast_ema"].iloc[-1] < minute["slow_ema"].iloc[-1]
                    ),
                    "five_minute_ema_aligned": (
                        five_minute["fast_ema"].iloc[-1]
                        > five_minute["slow_ema"].iloc[-1]
                        if option_type == "CE"
                        else five_minute["fast_ema"].iloc[-1]
                        < five_minute["slow_ema"].iloc[-1]
                    ),
                    "trends_aligned": True,
                }
            )
        return candidates

    def _find_contract(self, chain, option_type, strike):
        matches = chain[option_type]
        return min(matches, key=lambda row: abs(row["strike"] - strike), default=None)

    def _place_option_order(
        self, index_name, contract, transaction_type, quantity=None
    ):
        config = self.indices[index_name]
        return self._place_order(
            variety=self.kite.VARIETY_REGULAR,
            exchange=config["option_exchange"],
            tradingsymbol=contract["tradingsymbol"],
            transaction_type=transaction_type,
            quantity=quantity or self.execution_quantities[index_name],
            product=self.kite.PRODUCT_MIS,
            order_type=self.kite.ORDER_TYPE_MARKET,
            market_protection=-1,
        )

    def _place_order(self, **order_params):
        return self.kite.place_order(tag="ai_bot", **order_params)

    def _order_details(self, order_id):
        orders = self._kite_read("orders")
        return next(
            (order for order in orders if str(order.get("order_id")) == str(order_id)),
            None,
        )

    def _write_trade_audit(
        self,
        symbol,
        side,
        quantity,
        trigger_price,
        fill_price,
        exit_reason="",
        gross_pnl=None,
        pct_return=None,
        direction=None,
        lot_count=None,
        conviction_tier=None,
    ):
        slippage_points = (
            fill_price - trigger_price
            if side == self.kite.TRANSACTION_TYPE_BUY
            else trigger_price - fill_price
        )
        fieldnames = [
            "timestamp_ist",
            "symbol",
            "direction",
            "side",
            "qty",
            "trigger_signal_price",
            "average_fill_price",
            "slippage_points",
            "slippage_rupees",
            "exit_reason",
            "gross_pnl",
            "pct_return",
            "lot_count",
            "conviction_tier",
        ]
        file_exists = os.path.exists(self.trade_audit_filename)
        if file_exists and os.path.getsize(self.trade_audit_filename) > 0:
            with open(self.trade_audit_filename, "r", newline="") as audit_file:
                reader = csv.DictReader(audit_file)
                if not set(fieldnames).issubset(reader.fieldnames or []):
                    temp_name = None
                    try:
                        with tempfile.NamedTemporaryFile(
                            "w",
                            newline="",
                            dir=Path(self.trade_audit_filename).parent,
                            delete=False,
                        ) as temp_file:
                            temp_name = temp_file.name
                            writer = csv.DictWriter(
                                temp_file, fieldnames=fieldnames
                            )
                            writer.writeheader()
                            for row in reader:
                                writer.writerow(
                                    {
                                        field: row.get(field, "")
                                        for field in fieldnames
                                    }
                                )
                        os.replace(temp_name, self.trade_audit_filename)
                    finally:
                        if temp_name and os.path.exists(temp_name):
                            os.unlink(temp_name)
        with open(self.trade_audit_filename, "a", newline="") as audit_file:
            writer = csv.DictWriter(
                audit_file,
                fieldnames=fieldnames,
            )
            if not file_exists or os.path.getsize(self.trade_audit_filename) == 0:
                writer.writeheader()
            writer.writerow(
                {
                    "timestamp_ist": datetime.now(
                        ZoneInfo("Asia/Kolkata")
                    ).isoformat(),
                    "symbol": symbol,
                    "direction": direction or "",
                    "side": side,
                    "qty": quantity,
                    "trigger_signal_price": f"{trigger_price:.2f}",
                    "average_fill_price": f"{fill_price:.2f}",
                    "slippage_points": f"{slippage_points:.2f}",
                    "slippage_rupees": f"{slippage_points * quantity:.2f}",
                    "exit_reason": exit_reason,
                    "gross_pnl": "" if gross_pnl is None else f"{gross_pnl:.2f}",
                    "pct_return": "" if pct_return is None else f"{pct_return:+.2f}",
                    "lot_count": "" if lot_count is None else lot_count,
                    "conviction_tier": conviction_tier or "",
                }
            )

    def _audit_filled_order(
        self,
        order_id,
        symbol,
        side,
        requested_quantity,
        trigger_price,
        is_entry,
        exit_reason="",
        fallback_entry=None,
        direction=None,
        lot_count=None,
        conviction_tier=None,
    ):
        order = self._order_details(order_id)
        if not order:
            raise RuntimeError(f"Order {order_id} was not found in Kite orders.")
        filled_quantity = int(order.get("filled_quantity") or 0)
        fill_price = float(order.get("average_price") or 0.0)
        if filled_quantity <= 0 or fill_price <= 0:
            return 0

        quantity = min(filled_quantity, requested_quantity)
        gross_pnl = None
        pct_return = None
        if is_entry:
            previous = self.open_trade_audit.get(symbol)
            if previous:
                combined_qty = previous["quantity"] + quantity
                previous["entry_price"] = (
                    previous["entry_price"] * previous["quantity"]
                    + fill_price * quantity
                ) / combined_qty
                previous["quantity"] = combined_qty
            else:
                self.open_trade_audit[symbol] = {
                    "side": side,
                    "direction": direction or "",
                    "entry_price": fill_price,
                    "quantity": quantity,
                    "lot_count": lot_count or 1,
                    "conviction_tier": conviction_tier or "TIER_1_STANDARD",
                }
            if symbol != self.active_symbol:
                self.active_trade_peak_pct = 0.0
            self.active_symbol = symbol
            active_entry = self.open_trade_audit[symbol]
            self.active_qty = active_entry["quantity"]
            self.active_entry_price = active_entry["entry_price"]
            self.active_entry_side = active_entry["side"]
            self.active_direction = active_entry.get("direction") or direction
            self.active_lot_count = active_entry.get("lot_count", lot_count or 1)
            self.active_conviction_tier = active_entry.get(
                "conviction_tier", conviction_tier or "TIER_1_STANDARD"
            )
            self.active_trade_target_pct = self.trade_target_pct
            self.active_trade_stop_loss_pct = self.trade_stop_loss_pct
        else:
            entry = self.open_trade_audit.get(symbol) or fallback_entry
            if entry:
                matched_quantity = min(quantity, entry["quantity"])
                price_change = (
                    fill_price - entry["entry_price"]
                    if entry["side"] == self.kite.TRANSACTION_TYPE_BUY
                    else entry["entry_price"] - fill_price
                )
                gross_pnl = price_change * matched_quantity
                if entry["entry_price"] > 0:
                    pct_return = price_change / entry["entry_price"] * 100
                remaining = entry["quantity"] - matched_quantity
                if remaining > 0 and symbol in self.open_trade_audit:
                    self.open_trade_audit[symbol]["quantity"] = remaining
                else:
                    self.open_trade_audit.pop(symbol, None)
                if gross_pnl is not None:
                    self.session_pnl += gross_pnl
                direction = direction or entry.get("direction", "")
                lot_count = (
                    lot_count
                    or entry.get("lot_count")
                    or (self.active_lot_count if symbol == self.active_symbol else None)
                )
                conviction_tier = (
                    conviction_tier
                    or entry.get("conviction_tier")
                    or (
                        self.active_conviction_tier
                        if symbol == self.active_symbol
                        else None
                    )
                )
                if symbol == self.active_symbol:
                    self.active_qty = max(0, self.active_qty - matched_quantity)
                    if self.active_qty == 0:
                        self._reset_after_active_exit(symbol)

        self._write_trade_audit(
            symbol,
            side,
            quantity,
            trigger_price,
            fill_price,
            exit_reason=exit_reason,
            gross_pnl=gross_pnl,
            pct_return=pct_return,
            direction=direction,
            lot_count=lot_count,
            conviction_tier=conviction_tier,
        )
        self._persist_active_trade_state()
        return quantity

    def _reset_after_active_exit(self, symbol=None):
        if symbol:
            self.open_trade_audit.pop(symbol, None)
        self.confirmation_counts.clear()
        self.post_exit_cooldown_until = (
            time.monotonic() + self.post_exit_cooldown_seconds
        )
        self.active_symbol = None
        self.active_qty = 0
        self.active_entry_price = 0.0
        self.active_entry_side = None
        self.active_direction = None
        self.active_trade_target_pct = 0.0
        self.active_trade_stop_loss_pct = 0.0
        self.active_trade_peak_pct = 0.0
        self.active_lot_count = 0
        self.active_conviction_tier = None
        print("[POST-EXIT] Confirmations reset; 180-second entry cooldown started.")

    def _entry_is_allowed(self, candidate):
        direction = candidate.get("option_type", "CE")
        five_minute_close = float(candidate.get("five_minute_close", 0.0))
        five_minute_ema20 = float(candidate.get("five_minute_ema20", float("inf")))
        minute_close = float(candidate.get("minute_close", 0.0))
        minute_ema9 = float(candidate.get("minute_ema9", float("inf")))
        minute_ema21 = float(candidate.get("minute_ema21", float("nan")))
        rsi = float(candidate.get("rsi", float("inf")))
        if direction == "PE":
            trend_confirmed = (
                five_minute_close < five_minute_ema20
                and float(candidate.get("five_minute_adx", 0.0)) >= 20.0
                and 28.0 <= rsi <= 52.0
                and minute_close < minute_ema9 < minute_ema21
            )
            required_filter = (
                "5m close < EMA20, 5m ADX >= 20, "
                "1m RSI 28-52, and 1m close < EMA9 < EMA21"
            )
        else:
            trend_confirmed = (
                five_minute_close > five_minute_ema20
                and float(candidate.get("five_minute_adx", 0.0)) >= 20.0
                and 48.0 <= rsi <= 72.0
                and minute_close > minute_ema9 > minute_ema21
            )
            required_filter = (
                "5m close > EMA20, 5m ADX >= 20, "
                "1m RSI 48-72, and 1m close > EMA9 > EMA21"
            )
        if not trend_confirmed:
            print(
                "[SKIP] Trend-pullback filter failed "
                f"({required_filter} required)."
            )
            return False

        now_ist = datetime.now(ZoneInfo("Asia/Kolkata"))
        midday_start = now_ist.replace(hour=11, minute=30, second=0, microsecond=0)
        midday_end = now_ist.replace(hour=13, minute=15, second=0, microsecond=0)
        if midday_start <= now_ist < midday_end:
            print("[SKIP] New entries are blocked during the 11:30-13:15 IST chop window.")
            return False

        cooldown_remaining = self.post_exit_cooldown_until - time.monotonic()
        if cooldown_remaining > 0:
            print(
                f"[SKIP] Post-exit cooldown active ({cooldown_remaining:.0f}s remaining)."
            )
            return False

        daily_pnl = self._get_session_pnl()
        remaining_loss_room = daily_pnl + self.daily_max_loss
        if remaining_loss_room < self.minimum_daily_loss_buffer:
            print("[SKIP] Insufficient daily risk buffer remaining")
            return False
        return True

    def _submit_audited_entry(
        self,
        index_name,
        contract,
        side,
        candidate,
        quantity=None,
        lot_count=1,
        conviction_tier="TIER_1_STANDARD",
    ):
        quantity = quantity or self.execution_quantities[index_name]
        if not self._entry_is_allowed(candidate):
            return None, 0
        order_id = self._place_option_order(
            index_name, contract, side, quantity=quantity
        )
        if not self._wait_for_fill(order_id):
            try:
                self.kite.cancel_order(
                    variety=self.kite.VARIETY_REGULAR, order_id=order_id
                )
            except Exception:
                pass
        filled_quantity = self._audit_filled_order(
            order_id,
            contract["tradingsymbol"],
            side,
            quantity,
            float(contract["last_price"]),
            is_entry=True,
            direction=candidate.get("option_type"),
            lot_count=lot_count,
            conviction_tier=conviction_tier,
        )
        return order_id, filled_quantity

    def _wait_for_fill(self, order_id, timeout=10):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            history = self.kite.order_history(order_id)
            status = history[-1].get("status") if history else None
            if status == "COMPLETE":
                return True
            if status in ("CANCELLED", "REJECTED"):
                return False
            time.sleep(1)
        return False

    def _execution_profile(self, candidate):
        name = candidate["index"]
        score = float(candidate["score"])
        adx = float(candidate.get("five_minute_adx", 0.0))
        ultra_conviction = (
            adx >= 36.0
            and score >= 6.8
            and candidate.get("minute_ema_aligned", False)
            and candidate.get("five_minute_ema_aligned", False)
        )
        high_conviction = (
            adx >= 30.0 and score >= 5.8
        )
        if ultra_conviction:
            tier, lot_count, profile = "TIER_3_ULTRA", 3, "ultra"
        elif high_conviction:
            tier, lot_count, profile = "TIER_2_HIGH", 2, "high"
        else:
            tier, lot_count, profile = "TIER_1_STANDARD", 1, "standard"
        quantity = self.execution_quantities[name] * lot_count
        target, stop_loss = self.RISK_PROFILES[name][profile]
        return quantity, lot_count, target, stop_loss, tier

    def _execute_candidate(self, candidate):
        if candidate.get("mode") != "LONG":
            print(
                f"[SKIP] Unsupported strategy mode {candidate.get('mode')!r}; "
                "only LONG option entries are enabled."
            )
            return False
        if not self._entry_is_allowed(candidate):
            return False
        name = candidate["index"]
        chain = candidate["chain"]
        quantity, lot_count, target, stop_loss, tier = self._execution_profile(
            candidate
        )
        self.trade_target_pct = target
        self.trade_stop_loss_pct = stop_loss

        atm = round(candidate["spot"] / self.indices[name]["strike_step"]) * self.indices[name]["strike_step"]
        contract = self._find_contract(chain, candidate["option_type"], atm)
        if not contract or contract["last_price"] <= 0:
            return False
        order_id, filled_quantity = self._submit_audited_entry(
            name,
            contract,
            self.kite.TRANSACTION_TYPE_BUY,
            candidate,
            quantity,
            lot_count,
            tier,
        )
        print(
            f"[ORDER] {name} BUY {candidate['option_type']} "
            f"{contract['tradingsymbol']} "
            f"x{filled_quantity}; {lot_count}-lot {tier} "
            f"(score={candidate['score']:.2f}); order {order_id}"
        )
        return filled_quantity > 0

    @staticmethod
    def _position_pnl(position):
        pnl = position.get("pnl")
        if pnl is None:
            pnl = position.get("realised", 0.0) + position.get("unrealised", 0.0)
        return float(pnl or 0.0)

    def _get_symbol_daily_pnl(self, symbol):
        positions = self._kite_read("positions")
        return sum(
            self._position_pnl(position)
            for position in positions.get("day", [])
            if position.get("tradingsymbol") == symbol
        )

    def _get_daily_pnl(self):
        return self._get_session_pnl()

    def _get_session_pnl(self):
        return self.session_pnl + self._get_active_trade_pnl()

    def _get_active_trade_pnl(self):
        if not self.active_symbol or self.active_qty <= 0:
            return 0.0
        positions = self._kite_read("positions")
        position = next(
            (
                position
                for position in positions.get("net", [])
                if position.get("tradingsymbol") == self.active_symbol
                and position.get("product") == self.kite.PRODUCT_MIS
                and int(position.get("quantity") or 0) != 0
            ),
            None,
        )
        if not position:
            return 0.0
        position_quantity = int(position.get("quantity") or 0)
        expected_sign = (
            1 if self.active_entry_side == self.kite.TRANSACTION_TYPE_BUY else -1
        )
        if position_quantity * expected_sign <= 0:
            return 0.0

        quote_key = f"{position['exchange']}:{self.active_symbol}"
        quote = self._kite_read("ltp", quote_key)[quote_key]
        price_change = float(quote["last_price"]) - self.active_entry_price
        if self.active_entry_side == self.kite.TRANSACTION_TYPE_SELL:
            price_change = -price_change
        return price_change * min(self.active_qty, abs(position_quantity))

    def _get_live_bot_pnl(self):
        positions = self._kite_read("positions")
        open_positions = [
            position
            for position in positions.get("net", [])
            if position.get("product") == self.kite.PRODUCT_MIS
            and int(position.get("quantity") or 0) != 0
            and position.get("tradingsymbol") == self.active_symbol
            and self.active_symbol is not None
            and int(position.get("quantity") or 0)
            * (
                1
                if self.active_entry_side == self.kite.TRANSACTION_TYPE_BUY
                else -1
            )
            > 0
        ]
        quote_keys = {
            f"{position['exchange']}:{position['tradingsymbol']}"
            for position in open_positions
        }
        quotes = self._kite_read("ltp", *quote_keys) if quote_keys else {}
        live_prices = {
            f"{position['exchange']}:{position['tradingsymbol']}": float(
                quotes[
                    f"{position['exchange']}:{position['tradingsymbol']}"
                ]["last_price"]
            )
            for position in open_positions
        }
        trade_pnl = 0.0
        if open_positions and self.active_qty > 0:
            quote_key = f"{open_positions[0]['exchange']}:{self.active_symbol}"
            price_change = live_prices[quote_key] - self.active_entry_price
            if self.active_entry_side == self.kite.TRANSACTION_TYPE_SELL:
                price_change = -price_change
            trade_pnl = price_change * min(
                self.active_qty, abs(int(open_positions[0].get("quantity") or 0))
            )
        return open_positions, live_prices, self.session_pnl + trade_pnl, trade_pnl

    def _get_open_bot_positions(self):
        positions = self._kite_read("positions")
        return [
            position
            for position in positions.get("net", [])
            if int(position.get("quantity") or 0) != 0
            and position.get("product") == self.kite.PRODUCT_MIS
        ]

    def _manage_active_trade(self, ist=None):
        ist = ist or ZoneInfo("Asia/Kolkata")
        monitored = False
        while True:
            now_ist = datetime.now(ist)
            market_close = now_ist.replace(hour=15, minute=15, second=0, microsecond=0)
            if now_ist >= market_close:
                try:
                    self._square_off_mis_positions("EOD_SQUARE_OFF")
                except Exception as exc:
                    print(f"⚠️ EOD square-off failed; retrying shortly: {exc}")
                    time.sleep(2)
                    continue
                return monitored

            try:
                open_positions, live_prices, daily_pnl, trade_pnl = (
                    self._get_live_bot_pnl()
                )
            except Exception as exc:
                print(f"⚠️ Active trade LTP/P&L check failed; retrying in 2 seconds: {exc}")
                time.sleep(2)
                continue
            if not open_positions:
                if self.active_symbol is not None:
                    self._reset_after_active_exit(self.active_symbol)
                return monitored

            monitored = True
            quote_key = (
                f"{open_positions[0]['exchange']}:{self.active_symbol}"
            )
            current_ltp = live_prices[quote_key]
            price_change = current_ltp - self.active_entry_price
            if self.active_entry_side == self.kite.TRANSACTION_TYPE_SELL:
                price_change = -price_change
            pct_change = price_change / self.active_entry_price * 100
            previous_peak_pct = self.active_trade_peak_pct
            self.active_trade_peak_pct = max(previous_peak_pct, pct_change)
            if self.active_trade_peak_pct > previous_peak_pct:
                self._persist_active_trade_state()
            if self.active_trade_peak_pct >= 14.0:
                active_stop_floor = 9.5
                profit_lock_reason = "PROFIT_LOCK_S4"
            elif self.active_trade_peak_pct >= 11.0:
                active_stop_floor = 6.5
                profit_lock_reason = "PROFIT_LOCK_S3"
            elif self.active_trade_peak_pct >= 8.0:
                active_stop_floor = 3.5
                profit_lock_reason = "PROFIT_LOCK_S2"
            elif self.active_trade_peak_pct >= 5.5:
                active_stop_floor = 1.0
                profit_lock_reason = "PROFIT_LOCK_S1"
            else:
                active_stop_floor = -self.active_trade_stop_loss_pct
                profit_lock_reason = None
            print(
                f"[ACTIVE TRADE] {self.active_lot_count}-lot "
                f"{self.active_conviction_tier or 'TIER_1_STANDARD'} | "
                f"{pct_change:+.1f}% / peak {self.active_trade_peak_pct:+.1f}% "
                f"/ ₹{trade_pnl:+,.2f} | "
                f"SL Floor: {active_stop_floor:+.1f}% | "
                f"Session P&L: ₹{daily_pnl:,.2f}"
            )
            if pct_change <= active_stop_floor:
                reason = profit_lock_reason or "PER_TRADE_SL"
            elif pct_change >= self.active_trade_target_pct:
                reason = "PER_TRADE_TARGET"
            elif daily_pnl >= self.daily_target:
                reason = "DAILY_TARGET"
            elif daily_pnl <= -self.daily_max_loss:
                reason = "DAILY_SL"
            else:
                reason = None

            if reason:
                print(f"[ACTIVE TRADE] {reason} reached; closing bot positions.")
                try:
                    self._square_off_mis_positions(reason, live_prices)
                except Exception as exc:
                    print(f"⚠️ {reason} square-off failed; retrying shortly: {exc}")
                    time.sleep(2)
                else:
                    time.sleep(2)
                continue

            time.sleep(min(2, max(0, (market_close - datetime.now(ist)).total_seconds())))

    def _square_off_mis_positions(
        self, exit_reason="EOD_SQUARE_OFF", live_prices=None
    ):
        live_prices = live_prices or {}
        tracked_symbols = set(self.open_trade_audit)
        if self.active_symbol and self.active_qty > 0:
            tracked_symbols.add(self.active_symbol)
        if not tracked_symbols:
            print("[SQUARE-OFF] No tracked bot position to close.")
            return

        positions = self._kite_read("positions")
        open_positions = [
            position
            for position in positions.get("net", [])
            if position.get("product") == self.kite.PRODUCT_MIS
            and int(position.get("quantity") or 0) != 0
            and position.get("tradingsymbol") in tracked_symbols
        ]
        if not open_positions:
            print("[SQUARE-OFF] No open MIS net positions.")
            return

        failures = []
        for position in open_positions:
            symbol = position["tradingsymbol"]
            position_quantity = int(position["quantity"])
            entry = self.open_trade_audit.get(symbol)
            if entry is None and symbol == self.active_symbol:
                entry = {
                    "side": self.active_entry_side,
                    "direction": self.active_direction,
                    "entry_price": self.active_entry_price,
                    "quantity": self.active_qty,
                }
            if not entry:
                failures.append(f"{symbol}: missing tracked entry details")
                continue
            expected_sign = (
                1
                if entry["side"] == self.kite.TRANSACTION_TYPE_BUY
                else -1
            )
            if position_quantity * expected_sign <= 0:
                failures.append(
                    f"{symbol}: net position does not match the tracked entry side"
                )
                continue
            quantity = min(entry["quantity"], abs(position_quantity))
            transaction_type = (
                self.kite.TRANSACTION_TYPE_SELL
                if position_quantity > 0
                else self.kite.TRANSACTION_TYPE_BUY
            )
            try:
                order_id = self._place_order(
                    variety=self.kite.VARIETY_REGULAR,
                    exchange=position["exchange"],
                    tradingsymbol=position["tradingsymbol"],
                    transaction_type=transaction_type,
                    quantity=abs(quantity),
                    product=self.kite.PRODUCT_MIS,
                    order_type=self.kite.ORDER_TYPE_MARKET,
                    market_protection=-1,
                )
                if not self._wait_for_fill(order_id):
                    try:
                        self.kite.cancel_order(
                            variety=self.kite.VARIETY_REGULAR, order_id=order_id
                        )
                    except Exception:
                        pass
                quote_key = f"{position['exchange']}:{position['tradingsymbol']}"
                trigger_price = live_prices.get(
                    quote_key, float(position.get("last_price") or 0.0)
                )
                filled_quantity = self._audit_filled_order(
                    order_id,
                    position["tradingsymbol"],
                    transaction_type,
                    abs(quantity),
                    trigger_price,
                    is_entry=False,
                    exit_reason=exit_reason,
                    fallback_entry=entry,
                )
                if filled_quantity == 0:
                    raise RuntimeError(
                        f"Square-off order {order_id} did not fill any quantity."
                    )
                print(
                    f"[SQUARE-OFF] {position['tradingsymbol']} "
                    f"{transaction_type} x{abs(quantity)}; order {order_id}"
                )
            except Exception as exc:
                failures.append(f"{position.get('tradingsymbol', 'unknown')}: {exc}")

        if failures:
            raise RuntimeError(
                "Could not submit all MIS square-off orders: " + "; ".join(failures)
            )

    def _square_off_if_due(self, ist):
        now_ist = datetime.now(ist)
        market_close = now_ist.replace(hour=15, minute=15, second=0, microsecond=0)
        if now_ist >= market_close:
            self._square_off_bot_positions("EOD_SQUARE_OFF")

    def _square_off_bot_positions(self, exit_reason="EOD_SQUARE_OFF"):
        for attempt in range(2):
            try:
                self._square_off_mis_positions(exit_reason)
                return
            except KiteReadError as exc:
                if attempt == 0:
                    print(f"⚠️ Square-off positions read failed; retrying shortly: {exc}")
                    time.sleep(1)
                else:
                    raise

    def _check_circuit_breaker(self, daily_pnl):
        if daily_pnl >= self.daily_target:
            print(f"\n🏆 [TARGET MET] Daily P&L ₹{daily_pnl:,.2f}. Stopping for the day.")
            return True
        if daily_pnl <= -self.daily_max_loss:
            print(f"\n🛑 [CIRCUIT BREAKER] Daily loss ₹{abs(daily_pnl):,.2f}. Stopping for the day.")
            return True
        return False

    def _daily_exit_reason(self, daily_pnl):
        if daily_pnl >= self.daily_target:
            return "DAILY_TARGET"
        if daily_pnl <= -self.daily_max_loss:
            return "DAILY_SL"
        return "EOD_SQUARE_OFF"
        
    def run_self_analysis(self):
        print("🧠 [AI Core] Codespace analysis running on historical database logs...")
        if not os.path.exists(self.log_filename):
            print("📝 No historical logs found yet. Booting standard risk parameters.")
            return
            
        try:
            with open(self.log_filename, "r") as f:
                logs = json.load(f)
            if len(logs) < 5:
                return
                
            recent_losses = len([t for t in logs[-10:] if t['pnl'] < 0])
            if recent_losses > 3:
                print("⚠️ System Warning: Recent loss cluster detected.")
        except Exception as e:
            print(f"🔄 Memory load reset: {e}")

    def log_trade(self, strategy, pnl):
        trade_data = {"timestamp": time.time(), "strategy": strategy, "pnl": pnl}
        logs = []
        if os.path.exists(self.log_filename):
            try:
                with open(self.log_filename, "r") as f: logs = json.load(f)
            except: pass
        logs.append(trade_data)
        with open(self.log_filename, "w") as f:
            json.dump(logs, f, indent=4)

    def execute_live_cycle(self, cycles=None, poll_interval=30):
        try:
            self._run_live_cycle(cycles=cycles, poll_interval=poll_interval)
        finally:
            self._square_off_bot_positions("EOD_SQUARE_OFF")

    def _run_live_cycle(self, cycles=None, poll_interval=30):
        print("⚡ Live Kite session initiated. Scanning NIFTY, BANKNIFTY, and SENSEX...")
        ist = ZoneInfo("Asia/Kolkata")
        now_ist = datetime.now(ist)
        market_open = now_ist.replace(hour=9, minute=15, second=0, microsecond=0)
        if now_ist < market_open:
            print(f"[STANDBY] Waiting until {market_open:%H:%M} IST before scanning.")
            time.sleep((market_open - now_ist).total_seconds())

        now_ist = datetime.now(ist)
        market_close = now_ist.replace(hour=15, minute=15, second=0, microsecond=0)
        if now_ist >= market_close:
            print("[SESSION CLOSED] No new trades after 15:15 IST.")
            self._square_off_if_due(ist)
            return

        cycle = 0
        instruments_loaded = False

        while cycles is None or cycle < cycles:
            now_ist = datetime.now(ist)
            market_close = now_ist.replace(hour=15, minute=15, second=0, microsecond=0)
            if now_ist >= market_close:
                print("[SESSION CLOSED] No new trades after 15:15 IST.")
                break

            if not instruments_loaded:
                try:
                    self._load_market_instruments()
                    instruments_loaded = True
                except Exception as exc:
                    print(f"⚠️ Could not load market instruments; retrying next cycle: {exc}")
                    time.sleep(poll_interval)
                    continue

            try:
                daily_pnl = self._get_session_pnl()
            except Exception as exc:
                print(f"⚠️ Could not verify session P&L; retrying next cycle: {exc}")
                time.sleep(poll_interval)
                continue

            cycle += 1
            print(f"\n🔍 Cycle #{cycle} | Bot session P&L: ₹{daily_pnl:,.2f}")
            if self._check_circuit_breaker(daily_pnl):
                self._square_off_bot_positions(self._daily_exit_reason(daily_pnl))
                break
            try:
                if self._manage_active_trade(ist):
                    if cycles is None or cycle < cycles:
                        time.sleep(poll_interval)
                    continue
            except Exception as exc:
                print(f"⚠️ Could not manage the active bot trade; retrying next cycle: {exc}")
                if cycles is None or cycle < cycles:
                    time.sleep(poll_interval)
                continue

            scan_time = datetime.now(ist)
            midday_start = scan_time.replace(
                hour=11, minute=30, second=0, microsecond=0
            )
            midday_end = scan_time.replace(
                hour=13, minute=15, second=0, microsecond=0
            )
            if midday_start <= scan_time < midday_end:
                self.confirmation_counts.clear()
                print("[MIDDAY CHOP] No new entries from 11:30 to 13:15 IST.")
                if cycles is None or cycle < cycles:
                    time.sleep(poll_interval)
                continue

            candidates = []
            for name in self.indices:
                try:
                    analyzed = self._analyze_index(name)
                    candidates.extend(
                        candidate
                        for candidate in analyzed
                        if candidate["candle"] != self.last_order_candle.get(name)
                    )
                except Exception as exc:
                    print(f"⚠️ {name} scan failed: {exc}")

            setup_keys = {
                f"{candidate['index']}_{candidate['option_type']}"
                for candidate in candidates
            }
            self.confirmation_counts = {
                f"{name}_{direction}": (
                    self.confirmation_counts.get(f"{name}_{direction}", 0) + 1
                    if f"{name}_{direction}" in setup_keys
                    else 0
                )
                for name in self.indices
                for direction in ("CE", "PE")
            }
            candidates.sort(key=lambda candidate: candidate["score"], reverse=True)
            for name in self.indices:
                print(
                    f"[CONFIRMATIONS] {name} "
                    f"CE={self.confirmation_counts[f'{name}_CE']}/2 "
                    f"PE={self.confirmation_counts[f'{name}_PE']}/2"
                )
            for candidate in candidates:
                setup_key = f"{candidate['index']}_{candidate['option_type']}"
                print(
                    f"[SETUP] {candidate['index']} {candidate['option_type']} "
                    f"score={candidate['score']:.2f} "
                    f"confirmations={self.confirmation_counts[setup_key]}/2 "
                    f"RSI={candidate['rsi']:.1f} ADX={candidate['adx']:.1f} "
                    f"ATR%={candidate['atr_percent']:.3%}"
                )

            scan_time = datetime.now(ist)
            warmup_end = scan_time.replace(hour=9, minute=30, second=0, microsecond=0)
            market_close = scan_time.replace(hour=15, minute=15, second=0, microsecond=0)
            if scan_time >= market_close:
                print("[SESSION CLOSED] No new trades after 15:15 IST.")
                break

            if scan_time < warmup_end:
                print("[WARMUP] Scanning only; order placement is disabled until 09:30 IST.")
                eligible_candidates = []
            else:
                eligible_candidates = [
                    candidate
                    for candidate in candidates
                    if self.confirmation_counts[
                        f"{candidate['index']}_{candidate['option_type']}"
                    ] >= 2
                ]
            if not eligible_candidates and scan_time >= warmup_end:
                if candidates:
                    print("Waiting for two consecutive confirmations.")
                else:
                    print("No qualified multi-index setup this cycle.")

            for candidate in eligible_candidates:
                order_time = datetime.now(ist)
                order_cutoff = order_time.replace(
                    hour=15, minute=15, second=0, microsecond=0
                )
                order_warmup_end = order_time.replace(
                    hour=9, minute=30, second=0, microsecond=0
                )
                if order_time >= order_cutoff:
                    print("[SESSION CLOSED] No new trades after 15:15 IST.")
                    break
                if order_time < order_warmup_end:
                    print("[WARMUP] Scanning only; order placement is disabled until 09:30 IST.")
                    break

                try:
                    open_positions = self._get_open_bot_positions()
                except Exception as exc:
                    print(f"⚠️ Could not verify open bot positions; retrying next cycle: {exc}")
                    break
                if open_positions:
                    print("[TRADE SKIPPED] An open MIS position is still present.")
                    break

                try:
                    # Check bot-session P&L again immediately before trading.
                    daily_pnl = self._get_session_pnl()
                except Exception as exc:
                    print(f"⚠️ Could not verify session P&L; retrying next cycle: {exc}")
                    self._square_off_if_due(ist)
                    break
                if self._check_circuit_breaker(daily_pnl):
                    self._square_off_bot_positions(
                        self._daily_exit_reason(daily_pnl)
                    )
                    return
                order_time = datetime.now(ist)
                order_cutoff = order_time.replace(
                    hour=15, minute=15, second=0, microsecond=0
                )
                if order_time >= order_cutoff:
                    print("[SESSION CLOSED] No new trades after 15:15 IST.")
                    break

                name = candidate["index"]
                try:
                    self._entry_in_progress = True
                    try:
                        submitted = self._execute_candidate(candidate)
                    finally:
                        self._entry_in_progress = False
                except KiteReadError as exc:
                    print(f"⚠️ {name} scan paused; retrying next cycle: {exc}")
                    try:
                        self._manage_active_trade(ist)
                    except Exception as monitor_exc:
                        print(
                            "⚠️ Could not manage a position after the order error: "
                            f"{monitor_exc}"
                        )
                    break
                except Exception as exc:
                    print(f"⚠️ {name} order failed; continuing scan: {exc}")
                    try:
                        self._manage_active_trade(ist)
                    except Exception as monitor_exc:
                        print(
                            "⚠️ Could not manage a position after the order error: "
                            f"{monitor_exc}"
                        )
                    continue
                if submitted:
                    self.last_order_candle[name] = candidate["candle"]
                try:
                    if self._manage_active_trade(ist):
                        break
                except Exception as exc:
                    print(f"⚠️ Could not verify active trade P&L; retrying next cycle: {exc}")
                    break
                try:
                    daily_pnl = self._get_session_pnl()
                except Exception as exc:
                    print(f"⚠️ Could not verify session P&L; retrying next cycle: {exc}")
                    self._square_off_if_due(ist)
                    break
                if self._check_circuit_breaker(daily_pnl):
                    self._square_off_bot_positions(
                        self._daily_exit_reason(daily_pnl)
                    )
                    return
                if submitted:
                    break

            cycle_end = datetime.now(ist)
            if cycle_end >= cycle_end.replace(
                hour=15, minute=15, second=0, microsecond=0
            ):
                print("[SESSION CLOSED] No new trades after 15:15 IST.")
                break

            if cycles is not None and cycle >= cycles:
                break

            time.sleep(poll_interval)

        self._square_off_if_due(ist)

if __name__ == "__main__":
    bot = CodespaceSelfImprovingRobot()
    bot.execute_live_cycle()
