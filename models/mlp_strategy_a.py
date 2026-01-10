import torch
import torch.nn as nn

class MLP_Strategy_A(nn.Module):
  
  def __init__(self, 
    feature_size: int = 3, 
    hidden_size: int = 64, 
    output_size: int = 1,
    dropout_rate: float = 0.3,
    adjust_std: float = 0.03
  ):
    super().__init__()
    self.net = nn.Sequential(
      nn.Linear(feature_size, hidden_size),
      nn.ReLU(),
      nn.Dropout(dropout_rate),
      nn.Linear(hidden_size, output_size),
    )
    self.adjust_std = adjust_std

  def forward(self, x: torch.Tensor):
    return self.net(x).squeeze(-1) * self.adjust_std

