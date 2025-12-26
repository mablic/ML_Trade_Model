# QuantModel Backend

A machine learning-powered trading strategy system that uses LSTM neural networks to predict stock price movements and execute trading decisions.

## Overview

QuantModelBackend is a Python-based trading system that leverages deep learning to:

- Train LSTM models on historical stock data
- Test multiple model configurations for stability
- Backtest trading strategies to calculate profitability
- Predict next-day trading signals (UP/DOWN)

## Architecture

The backend is organized into modular components:

```
QuantModelBackend/
├── models/              # Neural network model definitions
│   ├── lstm_strategy_a.py
│   └── mlp_strategy_a.py
├── training/            # Model training and evaluation logic
│   ├── trainer.py       # LSTM_Trainer and MLP_Trainer classes
│   └── checkpoint/      # Saved models and parameters
├── data/                # Data loading and preprocessing
│   └── data_loader.py   # DataLoader class for yfinance data
├── strategies/          # Base strategy classes
│   └── base_strategy.py
├── main.py              # Main execution and orchestration
├── config.py            # Configuration constants
└── requirements.txt     # Python dependencies
```

## Core Components

### 1. **LSTM_Strategy_A_Selection()**

Performs comprehensive model selection and stability testing:

- **Hyperparameter Search**: Tests combinations of:

  - `mv_low`: Moving average lookback (3-10)
  - `mv_high`: Moving average window (4-20)
  - `lookback_periods`: LSTM sequence length (3-10)

- **Stability Testing**: Runs 100 simulations for each promising model to ensure consistent performance

- **Model Selection**: Identifies top 3 best-performing models based on:

  - Mean accuracy across runs
  - Standard deviation (lower is more stable)
  - Returns: Sorted by highest accuracy and lowest variance

- **Output**: Saves best 3 models to `checkpoints/` and their parameters to `model_params.txt`

### 2. **backtest()**

Generates predictions on historical data using trained models:

- **Data Preparation**: Loads 50 days of 15-minute AAPL data
- **Feature Engineering**:

  - Moving average changes (MV_Change_Percent)
  - Volume changes
  - Price direction (1 = up, 0 = down)

- **Prediction**: Each of the 3 models predicts price direction
- **Aggregation**: Results combined as "Result_Sum"

  - `1` = Buy signal (≥2 out of 3 models predict UP)
  - `0` = Sell/Hold signal (<2 models predict UP)

- **Output**: DataFrame with:
  - Date (index)
  - Close price
  - Individual model predictions
  - Aggregated signal (Result_Sum)

### 3. **calculate_profit(df_results)**

Calculates total P&L from backtest results:

- **Logic**:

  - **Entry**: When Result_Sum = 1 (BUY signal), record entry price
  - **Exit**: When Result_Sum = 0 (SELL signal), calculate profit = exit_price - entry_price
  - **Accumulate**: Sum all trade profits for total return

- **Parameters**:

  - `df_results`: DataFrame from backtest()
  - `lagging_periods`: Delay before acting on signal (default: 0)

- **Output**: Total profit in dollars

### 4. **make_prediction(data, model_number, feature_names)**

Loads a trained model and makes a single price direction prediction:

- **Inputs**:

  - `data`: Market data (Price, Volume, Direction, etc.)
  - `model_number`: Which of 3 models to use (1, 2, or 3)
  - Feature column names for input normalization

- **Process**:

  1. Load LSTM model from checkpoint
  2. Extract 3 features (MV_Change_Percent, Volume_Change, Direction)
  3. Forward pass through LSTM
  4. Return binary prediction (0 or 1)

- **Output**: Integer prediction (0 = DOWN, 1 = UP)

### 5. **load_next_data(mv_low, mv_high)**

Fetches latest market data with features for prediction:

- Loads past 1 day of 15-min data
- Computes all required features
- Returns clean DataFrame ready for prediction

### 6. **make_predictions_on_next_data()**

Gets next-day trading signal from all 3 models:

- Loads latest data
- Runs predictions through 3 best models
- **Signal**: BUY if ≥2 models predict UP, otherwise HOLD/SELL

- **Output**: Boolean (True = BUY, False = HOLD)

## Workflow

### Training Phase

```
LSTM_Strategy_A_Selection()
  ├─ Grid search hyperparameters
  ├─ Train LSTM for each combination
  ├─ Run 100 stability tests
  ├─ Rank by accuracy & stability
  └─ Save top 3 models → checkpoints/
```

### Backtesting Phase

```
backtest()
  ├─ Load historical data (50 days)
  ├─ Generate predictions for each 15-min candle
  ├─ Aggregate 3 model predictions
  └─ Return signal history with prices
     │
     └─→ calculate_profit()
           ├─ Simulate trades (Entry @ BUY, Exit @ SELL)
           ├─ Calculate P&L per trade
           └─ Return total profit
```

### Live Trading Phase

```
make_predictions_on_next_data()
  ├─ Fetch latest market data
  ├─ Run 3 models
  ├─ Aggregate predictions
  └─ Return tomorrow's action (BUY/HOLD)
```

## Key Features

### Feature Engineering

- **MV_Change_Percent**: Percentage change in moving averages (trend strength)
- **Volume_Change**: Ratio of current to previous volume (momentum)
- **Direction**: Whether previous candle closed UP (1) or DOWN (0)

### Model Ensemble

- Uses 3 independent LSTM models trained on different lookback periods
- Majority voting (2+ agree) reduces false signals
- More robust than single model predictions

### Input Validation

- Automatic data cleaning (removes NaN values)
- Feature normalization within LSTM
- Type checking for single-row (Series) vs multi-row (DataFrame) inputs

## Setup & Usage

### Installation

```bash
cd QuantModelBackend
pip install -r requirements.txt
```

### Running Model Selection

```python
from main import LSTM_Strategy_A_Selection
LSTM_Strategy_A_Selection()  # Takes ~30 min for full search
```

### Running Backtest

```python
from main import backtest, calculate_profit
df_results = backtest()
total_profit = calculate_profit(df_results)
print(f"Backtest P&L: ${total_profit:.2f}")
```

### Getting Tomorrow's Signal

```python
from main import make_predictions_on_next_data
should_buy = make_predictions_on_next_data()  # True = BUY, False = HOLD
```

## Configuration

Edit `config.py` to customize:

- `CHECKPOINT_DIR`: Where trained models are saved
- Data parameters (ticker, interval, look-back period)

## Model Architecture

**LSTM_Strategy_A**:

- Input: 3 features (MV_Change_Percent, Volume_Change, Direction)
- Hidden: 64 units with dropout
- Output: 1 (binary classification: UP/DOWN)
- Loss: Binary Cross-Entropy

## Data Source

- **Provider**: yfinance (Yahoo Finance)
- **Ticker**: AAPL
- **Interval**: 15-minute candles
- **Lookback**: 50 days for backtesting, 1 day for prediction

## Performance Metrics

- **Accuracy**: % of correct price direction predictions
- **Stability**: Standard deviation across test runs (lower = better)
- **Profit**: Total P&L from simulated trades on historical data

## Future Improvements

- [ ] Multi-symbol support
- [ ] Risk management (stop-loss, position sizing)
- [ ] Real-time data feeds
- [ ] Transaction costs in P&L calculation
- [ ] Walk-forward validation for robustness
- [ ] Custom commission/slippage modeling

## Dependencies

See `requirements.txt` for full list:

- `torch`: Deep learning framework
- `yfinance`: Stock data
- `pandas`: Data manipulation
- `numpy`: Numerical computing

---

**Last Updated**: December 2025
