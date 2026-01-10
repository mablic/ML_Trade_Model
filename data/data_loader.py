import yfinance as yf
import pandas as pd
import numpy as np
import pytz
from typing import Tuple, Optional


class DataLoader:
  
  def __init__(
    self,
    ticker: str,
    interval: str = '1d',
    start_date: str = '2024-01-01',
    end_date: str = '2024-12-31'
  ):
    self.ticker = ticker
    self.interval = interval
    self.start_date = start_date
    self.end_date = end_date
    self.df = None
    self.load_data()

  def load_data(self):
    try:
      self.df = yf.download(
        self.ticker,
        interval=self.interval,
        start=self.start_date,
        end=self.end_date,
        progress=False,
        auto_adjust=True
      )
      self.df.columns = self.df.columns.droplevel(1)
      
      # Convert index to CST timezone
      if self.df.index.tz is None:
        # Naive datetime, assume UTC
        self.df.index = self.df.index.tz_localize('UTC').tz_convert('US/Central')
      else:
        # Already has timezone info, convert to CST
        self.df.index = self.df.index.tz_convert('US/Central')
      
      return self.df
    except Exception as e:
      print(f"✗ Error loading data: {e}")
      return None

  def get_df(self) -> pd.DataFrame:
    return self.df

  def add_features_mv(self, low: int = 10, high: int = 20):
    low = int(low)
    high = int(high)
    self.df['MV_Low'] = self.df['Close'].shift(1).rolling(window=low).mean()
    self.df['MV_High'] = self.df['Close'].shift(1).rolling(window=high).mean()
    self.df['MV_Change'] = self.df['MV_High'].shift(1) - self.df['MV_Low'].shift(1)
    self.df['MV_Change_Percent'] = self.df['MV_Change'] / self.df['MV_Low'].shift(1)

  def add_features_volume(self):
    self.df['Volume_Change'] = self.df['Volume'].shift(1) / self.df['Volume'].shift(2)

  def add_direction(self):
    self.df['Direction'] = np.where(self.df['Close'].shift(1) > self.df['Close'].shift(2), 1, 0)
    self.df['Target_Direction'] = np.where(self.df['Close'] > self.df['Close'].shift(1), 1, 0)
