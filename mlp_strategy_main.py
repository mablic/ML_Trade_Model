import pandas as pd
import numpy as np
import yfinance as yf
import torch
import torch.nn as nn
import torch.optim as optim
import akshare as ak
import random
from data.data_loader_akshare import DataLoader_Akshare
from models.mlp_strategy_a import MLP_Strategy_A
from training.trainer import MLP_Trainer
from sklearn.metrics import r2_score
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
from lib.save_next_result_to_firebase import save_position_to_firebase

MODEL_TICKER = "105.TSLA"
MODEL_NAME = f"MLP_Strategy_A"

def set_seed(self, seed=42):
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  torch.cuda.manual_seed(seed)
  torch.cuda.manual_seed_all(seed)
  torch.backends.cudnn.deterministic = True
  torch.backends.cudnn.benchmark = False

def get_data():
  data_loader = DataLoader_Akshare(MODEL_TICKER)
  data_loader.get_data_us()
  data_loader.add_base_features(volume_ma=10, break_ma=10)  # Match Jupyter: volume_ma=10
  data_loader.add_lag_features()
  data_loader.add_volatility_features()
  data_loader.add_log_momentum_features()
  data = data_loader.get_df()
  data = data.dropna()
  return data

def train_model():
  data = get_data()
  # set_seed(42)
  # Calculate feature size correctly (excluding 'close', 'time', 'log_return')
  excluded_cols = ['close', 'time', 'log_return']
  feature_cols = [col for col in data.columns if col not in excluded_cols]
  feature_size = len(feature_cols)
  
  model = MLP_Strategy_A(feature_size=feature_size, hidden_size=64, output_size=1, dropout_rate=0.3, adjust_std=0.03)
  optimizer = torch.optim.Adam(model.parameters(), lr=0.001)  # Match Jupyter: lr=0.0001
  criterion = torch.nn.MSELoss()
  mlp_trainer = MLP_Trainer(data=data)
  mlp_trainer.setup_model(model, optimizer, criterion)
  
  # CRITICAL: Setup training data (this was missing!)
  mlp_trainer.setup_training_data(data, excluded_cols=excluded_cols, test_split=0.8)

  mlp_trainer.train(epochs=5000, stop_threshold=0.05) 
  mlp_trainer.get_final_loss_rate()
  mlp_trainer.save_model(params=None, model_name=f'{MODEL_NAME}_{MODEL_TICKER}', model_number=1)

def load_next_data():
  """Load the most recent data for prediction"""
  data_loader = DataLoader_Akshare(MODEL_TICKER)
  data_loader.get_data_us()
  data_loader.add_base_features(volume_ma=10, break_ma=10)
  data_loader.add_lag_features()
  data_loader.add_volatility_features()
  data_loader.add_log_momentum_features()
  data = data_loader.get_df()
  data = data.dropna()
  return data

def make_predictions_on_next_data():
  """Make prediction on next data and save to Firebase"""
  # Load the latest data
  data = load_next_data()
  
  # Get the most recent row (last candle)
  latest_data = data.iloc[-1]
  
  # Setup model and trainer
  excluded_cols = ['close', 'time', 'log_return']
  feature_cols = [col for col in data.columns if col not in excluded_cols]
  feature_size = len(feature_cols)
  
  model = MLP_Strategy_A(feature_size=feature_size, hidden_size=64, output_size=1, dropout_rate=0.3, adjust_std=1)
  optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
  criterion = torch.nn.MSELoss()
  mlp_trainer = MLP_Trainer(data=data)
  mlp_trainer.setup_model(model, optimizer, criterion)
  mlp_trainer.load_model(model_name=f'{MODEL_NAME}_{MODEL_TICKER}', model_number=1)
  
  # Predict next price
  next_price = mlp_trainer.get_next_price(data.iloc[-1:], model_name=f'{MODEL_NAME}_{MODEL_TICKER}')
  
  # Get current price
  current_price = latest_data['close']
  
  # Determine trade decision: BUY if next price > current price, else SELL
  trade_decision = 'BUY' if next_price > current_price else 'SELL'
  
  # Format date string
  date_key = latest_data['time'].strftime('%Y-%m-%d %H:%M:%S') if hasattr(latest_data['time'], 'strftime') else str(latest_data['time'])
  
  # Prepare candle data in the format expected by save_position_to_firebase
  candle_data = {
    'date': date_key,
    'open': float(latest_data['open']),
    'high': float(latest_data['high']),
    'low': float(latest_data['low']),
    'close': float(latest_data['close']),
    'volume': float(latest_data['volume']),
    'trade_position': trade_decision,
  }
  
  # Save to Firebase
  save_position_to_firebase(
    f'{MODEL_NAME}_{MODEL_TICKER}',
    candle_data,
    MODEL_TICKER,
    date_key,
    date_key
  )
  
  return {
    'date': date_key,
    'current_price': current_price,
    'predicted_next_price': next_price,
    'trade_decision': trade_decision
  }

def load_history_data():
  """Load historical data and save to Firebase - only last 20 data points"""
  # Load data
  data_loader = DataLoader_Akshare(MODEL_TICKER)
  data_loader.get_data_us()
  data_loader.add_base_features(volume_ma=10, break_ma=10)
  data_loader.add_lag_features()
  data_loader.add_volatility_features()
  data_loader.add_log_momentum_features()
  data = data_loader.get_df()
  data = data.dropna()
  
  # Only take the last 20 data points
  data = data.tail(20)
  
  # Get date range
  start_date_key = data['time'].iloc[0].strftime('%Y-%m-%d %H:%M:%S') if hasattr(data['time'].iloc[0], 'strftime') else str(data['time'].iloc[0])
  end_date_key = data['time'].iloc[-1].strftime('%Y-%m-%d %H:%M:%S') if hasattr(data['time'].iloc[-1], 'strftime') else str(data['time'].iloc[-1])
  
  # Iterate through the last 20 rows and save to Firebase
  for i in range(len(data)):
    row = data.iloc[i]
    date_key = row['time'].strftime('%Y-%m-%d %H:%M:%S') if hasattr(row['time'], 'strftime') else str(row['time'])
    
    # Prepare data in correct format (using MLP column names: lowercase)
    candle_data = {
      'date': date_key,
      'open': float(row['open']),
      'high': float(row['high']),
      'low': float(row['low']),
      'close': float(row['close']),
      'volume': float(row['volume']),
      'trade_position': ""
    }
    
    save_position_to_firebase(
      f'{MODEL_NAME}_{MODEL_TICKER}',
      candle_data,
      MODEL_TICKER,
      start_date_key,
      end_date_key
    )
  
  return data

if __name__ == "__main__":
  # train_model()
  # print(get_next_price())
  # result = make_predictions_on_next_data()
  # print(f"Prediction result: {result}")
  load_history_data()
