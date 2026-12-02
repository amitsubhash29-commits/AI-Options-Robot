# AI-Options-Robot

## Entry signal

New directional option entries require aligned momentum across three timeframes:

- **15m bias:** close and EMA20 are on the same side of EMA50, with ADX at least 20.
- **5m confirmation:** close is on the trend side of EMA20, EMA9/EMA21 are aligned, and ADX is at least 25.
- **1m trigger:** close and EMA9/EMA21 are aligned, RSI confirms direction (at or below 50 for PE, at or above 50 for CE), and the close extends beyond the previous 1m close.

The same setup must appear on two distinct 1-minute candles before the bot can enter. Existing session, position, cooldown, and daily-risk checks remain in force. These are configurable strategy thresholds in `robot.py`; validate changes against historical/paper trading before using live orders.