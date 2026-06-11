# Crypto Gann Swing Strategy with LightGBM ML Filter

This repository contains the backtesting harness and execution engine for a daily breakout swing trading strategy on crypto futures, integrated with a LightGBM Machine Learning filter.

---

## 1. Strategy Mechanics

### Rule-Based Entry Trigger (No ML)
- **Breakout Levels**: Each trading day, the previous day's **High (PDH)** and **Low (PDL)** are calculated as breakout levels.
- **Directional Bias**: **Gann F1 swing analysis** is computed on 4-hour bars to set the directional bias to `LONG`, `SHORT`, or `NEUTRAL`.
- **Breakout Entry**: When a 1-minute bar breaks through the level (PDH for LONG, PDL for SHORT) **AND** the active 4h bias agrees with that direction, a trade is entered at the exact level (or at the bar open if it gapped through).
- **Stop Loss (SL)**: Stop loss is placed at the opposite level (PDL for LONG, PDH for SHORT).
- **Take Profit (TP) Split**: The position is split 50/50:
  - **Lot 1**: Exits at **TP1 = 1R** (one risk-unit profit).
  - **Lot 2 (Runner)**: Exits at **TP2 = 3R** (three risk-units profit), with a trailing stop moved to break-even (BE) once Lot 1 hits TP1.

### Retracement Re-Entries
- When the price closes back through the entry level after the initial trade (indicating a potential "false breakout"), the strategy re-arms.
- If the price breaks the level again in the same direction, a new trade is entered.
- **Limit**: Up to **4 re-entries per coin per day** (allowing a maximum of 5 total entries per day) to capture multi-leg trends.

### ML Filter Layer
- A pre-trained **LightGBM Regressor** scores every trade signal in real-time.
- The model predicts the expected `net_R` (returns in risk-units) using a range of daily and intraday features.
- **Threshold**: Only signals predicting an expected return **> 0.10R** are executed; all signals below this threshold are skipped.

---

## 2. ML Model Details
The LightGBM model is an ensemble of 79 decision trees (maximum depth 5, 31 leaves).
- It evaluates market context (volatility, trend momentum, and multi-timeframe swing features) to predict expected net returns.
- Signals scoring below `0.10` are blocked, filtering out a high percentage of noise and low-EV trades.

---

## 3. Codebase Structure

- **[gann_swing_analysis.py](file:///c:/Sampath%20BSLP/Crypto_LGBM/gann_swing_analysis.py)**: Core strategy engine containing swing calculations, breakout entry/exit logic, stop loss/take profit updates, and ML signal evaluation.
- **[run_all.py](file:///c:/Sampath%20BSLP/Crypto_LGBM/run_all.py)**: Runner script that orchestrates downloading 1m coin data from QuestDB (port 9000), runs backtests across all 36 supported futures contracts, and aggregates performance.
- **[ml/](file:///c:/Sampath%20BSLP/Crypto_LGBM/ml)**: Contains feature extraction and model loading utilities.
  - `models/lgb_2026H1.txt`: Pre-trained LightGBM model.
  - `crypto_features.py`: Feature construction for 15m and daily bar series.

---

## 4. Run Instructions

Ensure your QuestDB database instance is running on `localhost` (port 9000) containing the 1-minute historical data tables.

### A. Run Backtests WITHOUT LightGBM (Before ML)
Runs the pure rule-based breakout strategy. Results are routed to `trades_no_ml/`.
```bash
python run_all.py --no-ml
```
- **Output trade logs**: `trades_no_ml/<SYMBOL>_trades.csv`
- **Output performance summary**: `backtest_summary_no_ml.csv` and `backtest_summary_no_ml.xlsx`

### B. Run Backtests WITH LightGBM (After ML)
Runs the strategy with the ML filter applied. Results are routed to `trades_ml/`.
```bash
python run_all.py --ml-threshold 0.10
```
- **Output trade logs**: `trades_ml/<SYMBOL>_trades.csv`
- **Output performance summary**: `backtest_summary_ml_0.10.csv` and `backtest_summary_ml_0.10.xlsx`

### Command Line Arguments
- `--bias-mode`: Directional bias timeframe (`intraday_4h` [default] or `daily_snapshot`).
- `--no-retrace`: Disable daily retracement re-entries.
- `--max-re-entries`: Maximum re-entries per day (default: `4`).
- `--sl-atr-mult`: ATR multiplier for stop loss (default: `0.0`, uses daily range).
- `--ml-threshold`: Minimum predicted net_R to take a signal (default: `0.10`).
- `--no-ml`: Bypass ML filter validation.
