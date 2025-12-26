import torch
import torch.nn as nn

class MLP_Strategy_A(nn.Module):
  
  def __init__(self, feature_size: int = 3, hidden_size: int = 8, output_size: int = 1):
    super().__init__()
    self.net = nn.Sequential(
      nn.Linear(feature_size, hidden_size),
      nn.ReLU(),
      nn.Dropout(0.1),
      nn.Linear(hidden_size, output_size),
    )

  def forward(self, x: torch.Tensor):
    return self.net(x).squeeze(1)

