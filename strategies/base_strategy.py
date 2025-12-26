from abc import ABC, abstractmethod
import torch
import torch.nn as nn
from typing import Dict, Any


class BaseStrategy(ABC):
  """Abstract base class for trading strategies"""
  
  def __init__(self, model: nn.Module, name: str):
    self.model = model
    self.name = name
    self.model.eval()  

