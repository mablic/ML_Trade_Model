from data import DataLoader
from models import LSTM_Strategy_A
from training import MLP_Trainer, LSTM_Trainer, CHECKPOINT_DIR
from datetime import datetime, timedelta
import torch
import numpy as np
import pandas as pd
import os

def get_data(ticker: str = "AAPL", interval: str = "15m", start_date: str = None, end_date: str = None):

  data_loader = DataLoader("AAPL", "15m", start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d"))
  data_loader.load_data()
  return data_loader

def MLP_Strategy_A_Selection():
  pass

def LSTM_Strategy_A_Selection():

  mv_low_range = 3
  mv_low_step = 11
  mv_high_range = 21
  lookback_periods_range = 3
  lookback_periods_step = 11
  simulations = 100

  end_date = datetime.now()
  start_date = end_date - timedelta(days=50)

  data_loader = get_data(
    ticker="AAPL",
    interval="15m",
    start_date=start_date,
    end_date=end_date
  )

  results = {}

  for mv_low in range(mv_low_range, mv_low_step):
    for mv_high in range(mv_low+1, mv_high_range):
      for lookback_periods in range(lookback_periods_range, lookback_periods_step):
        data_loader.add_features_mv(low=mv_low, high=mv_high)
        data_loader.add_features_volume()
        data_loader.add_direction()
        data = data_loader.get_df()
        data = data.dropna()

        model = LSTM_Strategy_A(input_size=3, hidden_size=64)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = torch.nn.BCELoss()

        lstm_trainer = LSTM_Trainer(data=data)
        lstm_trainer.setup_model(model, optimizer, criterion)
        lstm_trainer.setup_training_data(
          data, 
          lookback_periods=lookback_periods, 
          test_split=0.8, 
          target='Target_Direction',
          features=['MV_Change_Percent', 'Volume_Change', 'Direction']
        )
        result = lstm_trainer.train(epochs=100)
        results[mv_low, mv_high, lookback_periods] = result['accuracy']

  # find the best 10 results
  # stayablility testing
  sorted_results = sorted(results.items(), key=lambda x: x[1], reverse=True)
  best_10_results = sorted_results[:10]
  stability_results = {}

  print(f"Best 10 results: {best_10_results}")
  print(f"Stability testing...")

  for result in best_10_results:
    mv_low, mv_high, lookback_periods = result[0]
    print(f"Stability testing for {mv_low}, {mv_high}, {lookback_periods}...")
    for run in range(simulations):
      data_loader.add_features_mv(low=mv_low, high=mv_high)
      data_loader.add_features_volume()
      data_loader.add_direction()
      data = data_loader.get_df()
      data = data.dropna()
      model = LSTM_Strategy_A(input_size=3, hidden_size=64)
      optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
      criterion = torch.nn.BCELoss()
      lstm_trainer = LSTM_Trainer(data=data)
      lstm_trainer.setup_model(model, optimizer, criterion)
      lstm_trainer.setup_training_data(
        data, 
        lookback_periods=lookback_periods, 
        test_split=0.8, 
        target='Target_Direction',
        features=['MV_Change_Percent', 'Volume_Change', 'Direction']
      )
      result = lstm_trainer.train(epochs=100)
      key = (mv_low, mv_high, lookback_periods)
      if key not in stability_results:
        stability_results[key] = []
      stability_results[key].append(result['accuracy'])


  final_results = {}
  print(f"Final results: {final_results}")
  for result in stability_results:
    if result not in final_results:
      final_results[result] = []
    print(f"Final results for {result}: {np.mean(stability_results[result]):.2%} ± {np.std(stability_results[result]):.2%}")
    final_results[result].append(np.mean(stability_results[result]))
    final_results[result].append(np.std(stability_results[result]))

  sorted_final_results = sorted(
    final_results.items(), 
    key=lambda x: (-x[1][0], x[1][1])
  )
  top_three_results = sorted_final_results[:3]

  for result in top_three_results:
    print(f"Top three results: {result[0][0]}, {result[0][1]}, {result[0][2]}")
    print(f"Final results: {result[1][0]:.2%} ± {result[1][1]:.2%}")

  lstm_trainer.clear_model_params()
  for i, result in enumerate(top_three_results):
    print(f"Testing {i+1} of 3...")
    mv_low, mv_high, lookback_periods = result[0]
    data_loader.add_features_mv(low=mv_low, high=mv_high)
    data_loader.add_features_volume()
    data_loader.add_direction()
    data = data_loader.get_df()
    data = data.dropna()
    model = LSTM_Strategy_A(input_size=3, hidden_size=64)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.BCELoss()
    lstm_trainer = LSTM_Trainer(data=data)
    lstm_trainer.setup_model(model, optimizer, criterion)
    lstm_trainer.setup_training_data(
      data, 
      lookback_periods=lookback_periods, 
      test_split=0.8, 
      target='Target_Direction',
      features=['MV_Change_Percent', 'Volume_Change', 'Direction']
    )
    result = lstm_trainer.train(epochs=100)
    params = f"{mv_low},{mv_high},{lookback_periods}"
    lstm_trainer.save_model(params, f"LSTM_Strategy_A_{i+1}.pth")


def load_next_data(mv_low: int, mv_high: int):
  end_date = datetime.now()
  start_date = end_date - timedelta(days=1)
  data_loader = get_data(
    ticker="AAPL",
    interval="15m",
    start_date=start_date,
    end_date=end_date
  )
  data_loader.add_features_mv(low=mv_low, high=mv_high)
  data_loader.add_features_volume()
  data_loader.add_direction()
  data = data_loader.get_df()
  data = data.dropna()

  return data

def backtest():
  end_date = datetime.now()
  start_date = end_date - timedelta(days=50)
  data_loader = get_data(
    ticker="AAPL",
    interval="15m",
    start_date=start_date,
    end_date=end_date
  )
  data = data_loader.get_df()
  data = data.dropna()

  params = []
  with open(os.path.join(CHECKPOINT_DIR, 'model_params.txt'), 'r') as f:
    for line in f:
      mv_low, mv_high, lookback_periods = line.split(',')
      params.append([int(mv_low), int(mv_high), int(lookback_periods)])


  results = {}
  highest_param = 0
  for idx, param in enumerate(params):
    mv_low, mv_high, lookback_periods = param
    highest_param = max(highest_param, mv_low, mv_high)
    data['MV_Low_' + str(mv_low)] = data['Close'].rolling(window=mv_low).mean().shift(1)
    data['MV_High_' + str(mv_high)] = data['Close'].rolling(window=mv_high).mean().shift(1)
    data['MV_Change_' + str(mv_low) + '_' + str(mv_high)] = data['MV_High_' + str(mv_high)] - data['MV_Low_' + str(mv_low)]
    data['MV_Change_Percent_' + str(mv_low) + '_' + str(mv_high)] = data['MV_Change_' + str(mv_low) + '_' + str(mv_high)] / data['MV_Low_' + str(mv_low)]
  
  data['Volume_Change'] = data['Volume'].shift(1) / data['Volume'].shift(2)
  data['Direction'] = np.where(data['Close'].shift(1) > data['Close'].shift(2), 1, 0)
  data['Target_Direction'] = np.where(data['Close'] > data['Close'].shift(1), 1, 0)
  data = data.dropna()

  for idx, param in enumerate(params):
    mv_low, mv_high, lookback_periods = param
    for i in range(len(data)):
      if i <= highest_param:
        continue
      date_idx = data.index[i]
      each_data = data.iloc[i] 
      result = make_prediction(each_data, idx+1, f"MV_Change_Percent_{mv_low}_{mv_high}", f"Volume_Change", f"Direction")
      if date_idx not in results:
        results[date_idx] = {
          'Close': data.iloc[i]['Close'],
          'Result': str(result)
        }
      else:
        results[date_idx]['Result'] += ',' + str(result)

  df_results = pd.DataFrame.from_dict(results, orient='index')
  df_results['Result_Sum'] = df_results['Result'].apply(lambda x: 1 if sum(map(int, x.split(','))) >= 2 else 0)

  return df_results

def backtest_calculate_profit(lagging_periods: int = 0):

  df_results = backtest()
  profit = 0
  entry_price = 0
  total_profit = 0
  lagging_count = 0
  trades =[]

  for i in range(len(df_results)):
    row = df_results.iloc[i]
    if entry_price == 0 and row['Result_Sum'] == 1 and lagging_count == lagging_periods:
      entry_price = row['Close']
      trades.append(entry_price)
    elif entry_price != 0 and row['Result_Sum'] == 0 and lagging_count == lagging_periods:
      exit_price = row['Close']
      profit = exit_price - entry_price
      total_profit += profit
      entry_price = 0
      lagging_count = 0
    elif entry_price != 0 and row['Result_Sum'] == 0 and lagging_count < lagging_periods:
      lagging_count += 1
  return total_profit

def make_predictions_on_next_data():
  params = []
  with open(os.path.join(CHECKPOINT_DIR, 'model_params.txt'), 'r') as f:
    for line in f:
      mv_low, mv_high, lookback_periods = line.split(',')
      params.append([int(mv_low), int(mv_high), int(lookback_periods)])

  print(f"Params: {params}")
  results = []
  for i, param in enumerate(params):
    mv_low, mv_high, lookback_periods = param
    data = load_next_data(mv_low, mv_high)
    results.append(make_prediction(data, i+1))
  return sum(results) >= 2

def make_prediction(
    data: DataLoader, 
    model_number: int,
    MV_Change_Percent: str = 'MV_Change_Percent',
    Volume_Change: str = 'Volume_Change',
    Direction: str = 'Direction'
  ):
    
    # Create model FIRST
    model = LSTM_Strategy_A(input_size=3, hidden_size=64)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.BCELoss()

    lstm_trainer = LSTM_Trainer(data=data)
    lstm_trainer.setup_model(model, optimizer, criterion) 
    
    model_name = f"LSTM_Strategy_A_{model_number}.pth"
    lstm_trainer.load_model(model_name)
    
    # If data is a Series (single row), use directly; otherwise get last row
    if len(data.shape) == 1:
      selected_data = pd.Series([
        data[MV_Change_Percent], 
        data[Volume_Change], 
        data[Direction]
      ])
    else:
        selected_data = data[[MV_Change_Percent, Volume_Change, Direction]].iloc[-1]
    
    result = lstm_trainer.get_next_price(selected_data)
    # print(f"Result: {result}")

    return int(result)

if __name__ == "__main__":
  # LSTM_Strategy_A_Selection()
  # make_prediction()
  # make_predictions_on_next_data()

  for i in range(5):
    profit = backtest_calculate_profit(lagging_periods=i)
    print(f"Lagging periods: {i}, Profit: {profit}")

