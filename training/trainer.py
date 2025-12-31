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

class MLP_Trainer(Trainer):
  def __init__(
    self, 
    data: pd.DataFrame = None, 
    device: str = 'cpu', 
    # checkpoint_dir: str = CHECKPOINT_DIR
  ):
    super().__init__(data, device)

  def setup_training_data(self, data, lookback_periods=3, test_split=0.8):
    x, y = [], []

    for i in range(lookback_periods, len(data)):
      x.append(data.iloc[i-lookback_periods:i].values)
      y.append(data.iloc[i])
    
    split_index = int(len(x) * test_split)
    x = np.array(x, dtype=np.float32)
    y = np.array(y, dtype=np.float32)
    self.x_train = torch.from_numpy(x[:split_index])
    self.x_test = torch.from_numpy(x[split_index:])
    self.y_train = torch.from_numpy(y[:split_index])
    self.y_test = torch.from_numpy(y[split_index:])

  def train(self, epochs, lookback_periods=3, test_split=0.8):

    random.seed(42)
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
      self.test_loss = test_loss.item()
      self.train_loss = loss.item()
    print(f"Test Loss: {test_loss.item(): .6f},  Train Loss: {loss.item(): .6f}")
    return self.model

  def get_final_loss_rate(self):
    return self.test_loss / self.train_loss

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

      scaler_x = StandardScaler()
      original_shape = x_sequences.shape

      x_flat = x_sequences.reshape(-1, original_shape[-1])
      x_scaled_flat = scaler_x.fit_transform(x_flat)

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

  def save_model(self, params: str, model_name: str, model_number: int):

    # file_path = os.path.join(self.checkpoint_dir, 'model_params.txt')
    # 
    # if os.path.exists(file_path):
    #   with open(file_path, 'a') as f:
    #     f.writelines(params + '\n')
    # else:
    #   with open(file_path, 'w') as f:
    #     f.writelines(params + '\n')

    # # Save model locally
    # local_model_path = os.path.join(self.checkpoint_dir, model_name)
    # torch.save(self.model.state_dict(), local_model_path)
    # print(f"✅ Model saved locally: {local_model_path}")
    save_model_params_to_firebase(model_name, params)
    # Upload to Firebase Storage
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

  def get_next_price(self, data: pd.Series):
    if data is None:
      raise ValueError("Data is required")
    
    data_tensor = torch.FloatTensor(data.values).unsqueeze(0).unsqueeze(0)
    self.model.eval()
    with torch.no_grad():
      y_pred = self.model(data_tensor)
    return (y_pred > 0.5).float().item()