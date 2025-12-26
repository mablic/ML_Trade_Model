import torch
import torch.nn as nn

class LSTM_Strategy_A(nn.Module):
  def __init__(self, input_size: int = 1, hidden_size: int = 64):
      super().__init__()
      self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
      self.fc = nn.Linear(hidden_size, 1)
      self.sigmoid = nn.Sigmoid()
  
  def forward(self, x: torch.Tensor):
      lstm_out, _ = self.lstm(x)
      last_out = lstm_out[:, -1, :]
      return self.sigmoid(self.fc(last_out)).squeeze()        