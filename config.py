"""
Configuration settings for the trading model
"""

# Model Configuration
MODEL_CONFIG = {
    'feature_size': 10,
    'hidden_size': 20,
    'output_size': 3,  # BUY, HOLD, SELL
}

# Training Configuration
TRAINING_CONFIG = {
    'batch_size': 32,
    'epochs': 100,
    'learning_rate': 0.001,
    'test_split': 0.2,
    'random_seed': 42,
}

# Data Configuration
DATA_CONFIG = {
    'default_ticker': 'AAPL',
    'default_start_date': '2024-01-01',
    'default_end_date': '2024-12-31',
    'candle_interval': 30,  # minutes
}

# Trading Configuration
TRADING_CONFIG = {
    'position_size': 100,  # shares
    'max_loss_percent': 2.0,
    'take_profit_percent': 5.0,
}

