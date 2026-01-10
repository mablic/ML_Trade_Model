import akshare as ak
import pandas as pd
import numpy as np
import pytz

class DataLoader_Akshare:
  def __init__(self, ticker: str):
    self.ticker = ticker

  def get_data_us(self):
    self.df = pd.DataFrame()
    try:
      stock_us_hist_min_em_df = ak.stock_us_hist_min_em(symbol=self.ticker)
      stock_us_hist_min_em_df.columns = ['time', 'open', 'close', 'high', 'low', 'volume', 'volume amount', 'new']
      stock_us_hist_min_em_df['open'] = stock_us_hist_min_em_df['close'].shift(1)
      self.df=stock_us_hist_min_em_df.drop('new',axis=1)
      self.df['time'] = pd.to_datetime(self.df['time'])
      self.df['time'] = self.df['time'].dt.tz_localize('Asia/Shanghai').dt.tz_convert('US/Eastern')
    except Exception as e:
      print(f"✗ Error loading data from akshare: {e}")
    finally:
      pass
  
  def _calculate_macd(self, df: pd.DataFrame):
    ema_low = df['close'].shift(1).ewm(span=12, adjust=False).mean()
    ema_high = df['close'].shift(1).ewm(span=26, adjust=False).mean()
    dif = ema_low - ema_high
    dea = dif.ewm(span=9, adjust=False).mean()
    return dif - dea

  def add_base_features(self, volume_ma=20, break_ma=10):
    self.df['log_return']=np.log(self.df['close']/self.df['close'].shift(1))
    self.df['high_low_spread']=self.df['high'].shift(1) - self.df['low'].shift(1)
    self.df['close_open_spread']=self.df['close'].shift(1)-self.df['open'].shift(1)
    self.df['volume_change'] = self.df['volume'].shift(1)
    self.df['volume_ma']=self.df['volume'].shift(1).rolling(volume_ma).mean()
    self.df['volume_ratio']=self.df['volume'].shift(1) / self.df['volume_ma']
    self.df['macd_hist'] = self._calculate_macd(self.df)

    self.df[f'breakout_high_{break_ma}'] = (self.df['close'].shift(1) > self.df['high'].shift(2).rolling(break_ma).max()).astype(float)
    self.df[f'breakout_low_{break_ma}'] = (self.df['close'].shift(1) < self.df['low'].shift(2).rolling(break_ma).min()).astype(float)

  def fabinacci_features(self):
    x, y = 1, 2
    fab = []
    for _ in range(6):
      fab.append(y)
      x, y = y, x + y
    return fab[1:]

  def add_lag_features(self, windows: list[int] = [5,10,15,20]):
    for lag in self.fabinacci_features():
        self.df[f'close_lag_{lag}'] = self.df['close'].shift(lag)
        self.df[f'log_returns_lag_{lag}'] = self.df['log_return'].shift(lag)
        # self.df[f'volume_lag_{lag}'] = self.df['volume'].shift(lag)

    for window in windows:
        self.df[f'ma_{window}'] = self.df['close'].shift(1).rolling(window).mean()
        self.df[f'volume_{window}'] = self.df['volume'].shift(1).rolling(window).mean()

  def add_volatility_features(self):
    for window in self.fabinacci_features():
        self.df[f'volatility_{window}'] = self.df['close'].shift(1).rolling(window).std()

  def add_log_momentum_features(self, periods: list[int] = [3, 5, 10, 20]):
    for period in periods:
        self.df[f'mom_log_{period}'] = np.log(self.df['close'].shift(1) / self.df['close'].shift(period+1))

  def get_df(self):
    return self.df