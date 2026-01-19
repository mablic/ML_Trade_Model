import torch
import torch.nn as nn
import numpy as np
import os
import pandas as pd
import random
import io
from typing import Tuple, Dict, Any
from datetime import datetime
from sklearn.preprocessing import StandardScaler
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from lib.save_next_result_to_firebase import (
    save_model_params_to_firebase,
    get_model_params_from_firebase,
)
from lib.save_model_to_firestore import (
    upload_model_to_firebase,
    download_model_from_firebase,
    save_scaler_to_firestore_params,
    get_scaler_from_firestore_params,
)

# CHECKPOINT_DIR = 'QuantModelBackend/checkpoints'

class Trainer(nn.Module):
  
  def __init__(
    self,
    data: pd.DataFrame = None,
    device: str = 'cpu',
    # checkpoint_dir: str = 'CHECKPOINT_DIR'
  ):
    super().__init__()
    self.data = data
    self.device = device
    # self.checkpoint_dir = checkpoint_dir
    
    # os.makedirs(checkpoint_dir, exist_ok=True)
    # os.makedirs(os.path.join(checkpoint_dir, 'model_params.txt'), exist_ok=True)

  def setup_model(self, model, optimizer, criterion):
    self.model = model
    self.optimizer = optimizer
    self.criterion = criterion
    self.scaler = StandardScaler()

  def save_model(self, 
    params: str, 
    model_name: str, 
    model_number: int,
    scaler: StandardScaler = None
  ):

    if params is not None:
      save_model_params_to_firebase(model_name, params)
    # Upload to Firebase Storage

    scaler_to_save = scaler if scaler is not None else getattr(self, 'scaler', None)
    if scaler_to_save is not None:
      save_scaler_to_firestore_params(scaler_to_save, model_name)

    upload_model_to_firebase(self.model, model_name, model_number)

  def load_model(self, model_name: str, model_number: int):
    # Download model bytes from Firebase
    model_bytes = download_model_from_firebase(model_name, model_number)
    
    # Validate model_bytes before using
    if model_bytes is None:
      raise ValueError(f"Failed to download model {model_name}_{model_number}: download returned None")
    
    if len(model_bytes) == 0:
      raise ValueError(f"Downloaded model {model_name}_{model_number} is empty")
    
    # Load using torch.load
    buffer = io.BytesIO(model_bytes)
    state_dict = torch.load(buffer, weights_only=False)
    self.model.load_state_dict(state_dict)
    
    # Also load the scaler from Firebase Storage
    try:
      self.scaler = get_scaler_from_firestore_params(model_name)
    except Exception as e:
      import logging
      logger = logging.getLogger(__name__)
      logger.warning(f"Could not load scaler for {model_name}: {str(e)}")
      # Don't raise - scaler might not exist for older models

class MLP_Trainer(Trainer):
  def __init__(
    self, 
    data: pd.DataFrame = None, 
    device: str = 'cpu', 
    # checkpoint_dir: str = CHECKPOINT_DIR
  ):
    super().__init__(data, device)

  def setup_training_data(self, 
    data=None, excluded_cols=['close','time','log_return'], 
    test_split=0.8
  ):
    # Use passed data parameter if provided, otherwise use self.data
    df = data if data is not None else self.data
    if df is None:
      raise ValueError("Data is required")
    
    feature_cols=[col for col in df.columns if col not in excluded_cols]
    X = df[feature_cols]
    y = df['log_return']

    X = X[:-1]
    y = y[:-1]

    self.scaler = StandardScaler()
    X_scaled = self.scaler.fit_transform(X)
    
    split_idx = int(len(X) * test_split)
    X_train = X_scaled[:split_idx]
    X_test = X_scaled[split_idx:]
    y_train = y[:split_idx]
    y_test = y[split_idx:]

    self.X_train_tensor = torch.FloatTensor(X_train)
    self.y_train_tensor = torch.FloatTensor(y_train.values)
    self.X_test_tensor = torch.FloatTensor(X_test)
    self.y_test_tensor = torch.FloatTensor(y_test.values)

    return feature_cols

  def train(self, 
    epochs: int = 5000,
    stop_threshold: float = 0.01
  ):
    # Note: Seed should be set BEFORE model creation, not here
    # Keeping this for backward compatibility but it won't affect model initialization
    # self.set_seed(42) 
    n_epochs=epochs
    train_losses, test_losses = [], []

    for epoch in range(n_epochs):
      self.model.train()
      self.optimizer.zero_grad()
      y_pred = self.model(self.X_train_tensor)
      loss = self.criterion(y_pred, self.y_train_tensor)
      loss.backward()
      self.optimizer.step()
      train_losses.append(loss.item())

      self.model.eval()
      with torch.no_grad():
          y_test_pred = self.model(self.X_test_tensor)
          test_loss = self.criterion(y_test_pred, self.y_test_tensor)
          test_losses.append(test_loss.item())

      stop_sign = test_loss.item() / loss.item()
      if (epoch + 1) % 20 == 0:
          print(f'Epoch [{epoch+1}/{n_epochs}], Train Loss: {loss.item():.4f}, Test Loss: {test_loss.item():.4f}, Test/Train: {stop_sign: 2}')
          if abs(stop_sign - 1) <= stop_threshold:
              break
    self.y_test_pred = y_test_pred

  def get_final_loss_rate(self):
    y_pred_np = self.y_test_pred.cpu().numpy()
    y_true_np = self.y_test_tensor.cpu().numpy()

    accuracy = ((y_pred_np > 0) == (y_true_np > 0)).mean()
    correlation = np.corrcoef(y_pred_np, y_true_np)[0, 1]

    positions = np.sign(y_pred_np[:-1])
    actual_returns = y_true_np[1:]

    strategy_returns = positions * actual_returns

    cumulative_log_return = np.cumsum(strategy_returns)
    portfolio_value = np.exp(cumulative_log_return)

    total_return = portfolio_value[-1] - 1

    print(f"  Accuracy: {accuracy:.2%}")
    print(f"  M mean: {y_pred_np.mean():.6f}, std: {y_pred_np.std():.6f}")
    print(f"  T mean: {y_true_np.mean():.6f}, std: {y_true_np.std():.6f}")
    print(f"  IC: {correlation:.4f}")
    print(f"  IC²: {correlation**2:.6f}")
    print(f"  Strategy Total Return: {total_return:.2%}")

  def get_next_price(self, 
    data: pd.Series,
    excluded_cols=['close','time','log_return'],
    model_name: str = None
  ):
    import logging
    logger = logging.getLogger(__name__)
    
    try:
      logger.info("🔮 get_next_price called")
      if data is None:
        raise ValueError("Data is required")
      
      logger.info(f"📊 Data shape: {data.shape if hasattr(data, 'shape') else 'N/A'}, columns: {list(data.columns) if hasattr(data, 'columns') else 'N/A'}")
      
      # Load scaler if not available
      if not hasattr(self, 'scaler') or self.scaler is None:
        logger.info("📥 Scaler not found, loading from Firebase...")
        if model_name is None:
          raise ValueError("Scaler not found and model_name not provided. Please call setup_training_data() first or provide model_name.")
        try:
          self.scaler = get_scaler_from_firestore_params(model_name)
          logger.info("✅ Scaler loaded successfully")
        except Exception as e:
          logger.error(f"❌ Failed to load scaler: {str(e)}")
          raise ValueError(f"Could not load scaler for {model_name}: {str(e)}")
      else:
        logger.info("✅ Scaler already available")
      
      feature_cols = [col for col in data.columns if col not in excluded_cols]
      logger.info(f"📊 Feature columns ({len(feature_cols)}): {feature_cols[:5]}...")
      X = data[feature_cols]  # Keep as DataFrame to match how scaler was fitted (with feature names)
      
      logger.info("🔢 Scaling features...")
      X_scaled = self.scaler.transform(X)  # Pass DataFrame directly to avoid feature name mismatch warning
      logger.info(f"✅ Features scaled: shape {X_scaled.shape}")
      
      X_tensor = torch.FloatTensor(X_scaled)
      
      logger.info("🤖 Running model prediction...")
      self.model.eval()
      with torch.no_grad():
          y_pred = self.model(X_tensor)
      logger.info(f"✅ Model prediction complete: {y_pred}")
      
      current_price = data['close'].iloc[-1] if hasattr(data, 'iloc') else data['close']
      logger.info(f"💰 Current price: {current_price}")
      
      predicted_log_return = y_pred[-1].item() if len(y_pred.shape) > 0 else y_pred.item()
      logger.info(f"📈 Predicted log return: {predicted_log_return}")
      
      next_price = current_price * np.exp(predicted_log_return)
      logger.info(f"✅ Next price calculated: {next_price}")
      
      return next_price
    except Exception as e:
      logger.error(f"❌ Error in get_next_price: {str(e)}", exc_info=True)
      raise

class LSTM_Trainer(Trainer):
  def __init__(
      self, 
      data: pd.DataFrame = None, 
      device: str = 'cpu', 
      # checkpoint_dir: str = CHECKPOINT_DIR
    ):
      super().__init__(data, device)

  def setup_training_data(self, 
      data: pd.DataFrame, 
      lookback_periods: int = 3, 
      test_split: float = 0.8, 
      target: str = 'Direction', 
      features: list[str] = None
    ):
      if features is None:
        raise ValueError("Features are required")
      
      x = data[features].values
      y = data[target].values
      
      x_sequences = []
      y_sequences = []

      for i in range(lookback_periods, len(x)):
          sequence = x[i-lookback_periods:i]
          x_sequences.append(sequence)
          
          y_sequences.append(y[i])

      x_sequences = np.array(x_sequences) 
      y_sequences = np.array(y_sequences)

      self.scaler = StandardScaler()
      original_shape = x_sequences.shape

      x_flat = x_sequences.reshape(-1, original_shape[-1])
      x_scaled_flat = self.scaler.fit_transform(x_flat)

      x = x_scaled_flat.reshape(original_shape)
      y = y_sequences
      
      split = int(len(x) * test_split)
      self.x_train = torch.FloatTensor(x[:split])
      self.y_train = torch.FloatTensor(y[:split])
      self.x_test = torch.FloatTensor(x[split:])
      self.y_test = torch.FloatTensor(y[split:])

  def train(self, epochs):
    for epoch in range(epochs):
      self.model.train()
      self.optimizer.zero_grad()

      y_pred = self.model(self.x_train)
      loss = self.criterion(y_pred, self.y_train)
      loss.backward()

      torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
      self.optimizer.step()

    self.model.eval()
    with torch.no_grad():
      y_pred = self.model(self.x_test)
      test_loss = self.criterion(y_pred, self.y_test)
      predictions = (y_pred > 0.5).float()
      accuracy = (predictions == self.y_test).float().mean()
    
    # print(f"Test Loss: {test_loss.item(): .6f},  Train Loss: {loss.item(): .6f},  Accuracy: {accuracy.item(): .6f}")

    results = {
      'test_loss': test_loss.item(),
      'train_loss': loss.item(),
      'accuracy': accuracy.item()
    }
    return results

  # def clear_model_params(self):
  #   file_path = os.path.join(self.checkpoint_dir, 'model_params.txt')
  #   if os.path.exists(file_path):
  #     os.remove(file_path)

  def get_next_price(self, data: pd.Series):
    if data is None:
      raise ValueError("Data is required")
    
    if not hasattr(self, 'scaler') or self.scaler is None:
      raise ValueError("Scaler not found. Please call setup_training_data() first.")
    
    # Convert Series to array and ensure 2D
    data_array = data.values if hasattr(data, 'values') else np.array(data)
    if len(data_array.shape) == 1:
      data_array = data_array.reshape(1, -1)
    
    # Scale the data using the fitted scaler
    data_scaled = self.scaler.transform(data_array)
    
    # Reshape for LSTM: (batch, sequence_length, features)
    # Assuming data is already a sequence, reshape to (1, sequence_length, features)
    if len(data_scaled.shape) == 2:
      data_scaled = data_scaled.reshape(1, data_scaled.shape[0], data_scaled.shape[1])
    
    data_tensor = torch.FloatTensor(data_scaled)
    self.model.eval()
    with torch.no_grad():
      y_pred = self.model(data_tensor)
    return (y_pred > 0.5).float().item()