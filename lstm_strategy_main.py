from data import DataLoader
from models import LSTM_Strategy_A
from training import MLP_Trainer, LSTM_Trainer
from datetime import datetime, timedelta
import torch
import numpy as np
import pandas as pd
import os
import pytz
from lib.save_next_result_to_firebase import get_model_params_from_firebase, save_position_to_firebase

MODEL_TICKER = "AAPL"
MODEL_NAME = f"LSTM_Strategy_A_{MODEL_TICKER}"
INTERVAL = "15m"
MV_LOW_RANGE = 3
MV_LOW_STEP = 11
MV_HIGH_RANGE = 21
LOOKBACK_PERIODS_RANGE = 3
LOOKBACK_PERIODS_STEP = 11
SIMULATIONS = 100

def get_data(
    ticker: str = MODEL_TICKER, 
    interval: str = INTERVAL, 
    start_date: str = None, 
    end_date: str = None):
  
  cst = pytz.timezone('US/Central')
  start_utc = cst.localize(start_date).astimezone(pytz.UTC).strftime('%Y-%m-%d')
  end_utc = cst.localize(end_date).astimezone(pytz.UTC).strftime('%Y-%m-%d')

  data_loader = DataLoader(ticker, interval, start_utc, end_utc)
  data_loader.load_data()
  return data_loader

def LSTM_Strategy_A_Selection():
  mv_low_range = MV_LOW_RANGE
  mv_low_step = MV_LOW_STEP
  mv_high_range = MV_HIGH_RANGE
  lookback_periods_range = LOOKBACK_PERIODS_RANGE
  lookback_periods_step = LOOKBACK_PERIODS_STEP
  simulations = SIMULATIONS

  end_date = datetime.now()
  start_date = end_date - timedelta(days=50)

  data_loader = get_data(
    ticker=MODEL_TICKER,
    interval=INTERVAL,
    start_date=start_date,
    end_date=end_date
  )

  results = {}
  current_combination = 0
  
  for mv_low in range(mv_low_range, mv_low_step):
    for mv_high in range(mv_low+1, mv_high_range):
      for lookback_periods in range(lookback_periods_range, lookback_periods_step):
        current_combination += 1
        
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
        accuracy = result['accuracy']
        results[mv_low, mv_high, lookback_periods] = accuracy
        print(f"Testing params: mv_low={mv_low}, mv_high={mv_high}, lookback={lookback_periods}")
  # find the best 10 results
  # stability testing
  sorted_results = sorted(results.items(), key=lambda x: x[1], reverse=True)
  best_10_results = sorted_results[:10]
  
  stability_results = {}
  stability_results = {}

  for idx, result in enumerate(best_10_results, 1):
    mv_low, mv_high, lookback_periods = result[0]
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
    mean_acc = np.mean(stability_results[key])
    std_acc = np.std(stability_results[key])
    print(f"Stability results: mv_low={mv_low}, mv_high={mv_high}, lookback={lookback_periods}, mean_acc={mean_acc}, std_acc={std_acc}")

  final_results = {}
  for result in stability_results:
    if result not in final_results:
      final_results[result] = []
    mean_acc = np.mean(stability_results[result])
    std_acc = np.std(stability_results[result])
    final_results[result].append(mean_acc)
    final_results[result].append(std_acc)

  sorted_final_results = sorted(
    final_results.items(), 
    key=lambda x: (-x[1][0], x[1][1])
  )
  top_three_results = sorted_final_results[:3]
  
  for i, result in enumerate(top_three_results):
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
    params = {f"params{i+1}": f"{mv_low},{mv_high},{lookback_periods}"}
    lstm_trainer.save_model(params, MODEL_NAME, i+1)
    print(f"Saved model: mv_low={mv_low}, mv_high={mv_high}, lookback={lookback_periods}")

def load_next_data(mv_low: int, mv_high: int):
  end_date = datetime.now() + timedelta(days=1)
  start_date = end_date - timedelta(days=7)

  data_loader = get_data(
    ticker=MODEL_TICKER,
    interval=INTERVAL,
    start_date=start_date,
    end_date=end_date
  )
  data_loader.add_features_mv(low=mv_low, high=mv_high)
  data_loader.add_features_volume()
  data_loader.add_direction()
  data = data_loader.get_df()
  data = data.dropna()

  return data.iloc[-1]

def backtest():
  end_date = datetime.now()
  start_date = end_date - timedelta(days=7)

  data_loader = get_data(
    ticker=MODEL_TICKER,
    interval=INTERVAL,
    start_date=start_date,
    end_date=end_date
  )
  data = data_loader.get_df()
  data = data.dropna()

  params = []
  # with open(os.path.join(CHECKPOINT_DIR, 'model_params.txt'), 'r') as f:
  #   for line in f:
  #     mv_low, mv_high, lookback_periods = line.split(',')
  #     params.append([int(mv_low), int(mv_high), int(lookback_periods)])
  params = get_model_params_from_firebase(MODEL_NAME)

  results = {}
  highest_param = 0

  for idx, param in enumerate(params):
    mv_low, mv_high, lookback_periods = map(int, param.split(','))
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
    mv_low, mv_high, lookback_periods = map(int, param.split(','))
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
  df_results['Result_Sum'] = df_results['Result'].apply(lambda x: 1 if sum(map(lambda y: int(float(y)), x.split(','))) >= 2 else 0)

  return df_results

def backtest_calculate_profit(lagging_periods: int = 0):

  df_results = backtest()
  profit = 0
  entry_price = 0
  entry_date = None
  total_profit = 0
  lagging_count = 0
  trades = []

  for i in range(len(df_results)):
    row = df_results.iloc[i]
    current_date = df_results.index[i]
    
    if entry_price == 0 and row['Result_Sum'] == 1 and lagging_count == lagging_periods:
      # OPEN POSITION
      entry_price = row['Close']
      entry_date = current_date
      
      trades.append({'entry': entry_price, 'date': entry_date})
      
    elif entry_price != 0 and row['Result_Sum'] == 0 and lagging_count == lagging_periods:
      # CLOSE POSITION
      exit_price = row['Close']
      profit = exit_price - entry_price
      total_profit += profit
      
      entry_price = 0
      entry_date = None
      lagging_count = 0
      
    elif entry_price != 0 and row['Result_Sum'] == 0 and lagging_count < lagging_periods:
      lagging_count += 1
  
  # print(f"Total profit: {total_profit}")
  return total_profit

def make_predictions_on_next_data():
  params = get_model_params_from_firebase(MODEL_NAME)
  
  results = {}
  for i, param in enumerate(params):
    mv_low, mv_high, lookback_periods = map(int, param.split(','))
    data = load_next_data(mv_low, mv_high)
    result = make_prediction(data, i+1)
    date_key = data.name.strftime('%Y-%m-%d %H:%M:%S')
    if date_key not in results:
      results[date_key] = 0
    results[date_key] += result

  vote_sum = results[date_key] if date_key in results else 0
  trade_decision = 'BUY' if vote_sum >= 2 else 'SELL'
  
  candle_data = {
    'date': date_key,
    'open': data['Open'],
    'high': data['High'],
    'low': data['Low'],
    'close': data['Close'],
    'volume': data['Volume'],
    'trade_position': trade_decision,
  }
  # print(f"candle_data: {candle_data}")
  save_position_to_firebase(
    MODEL_NAME, 
    candle_data, 
    MODEL_TICKER, 
    date_key,
    date_key
  )
  return results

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
    
    model_name = MODEL_NAME
    lstm_trainer.load_model(model_name, model_number)
    
    # If data is a Series (single row), use directly; otherwise get last row
    if len(data.shape) == 1:
      selected_data = pd.Series([
        data[MV_Change_Percent], 
        data[Volume_Change], 
        data[Direction]
      ])
    else:
        selected_data = data[[MV_Change_Percent, Volume_Change, Direction]].iloc[-1]
    
    prediction = lstm_trainer.get_next_price(selected_data)

    return prediction


def load_history_data():
  end_date = datetime.now() + timedelta(days=1)
  start_date = end_date - timedelta(days=5)

  data_loader = get_data(
    ticker=MODEL_TICKER,
    interval=INTERVAL,
    start_date=start_date,
    end_date=end_date
  )
  data = data_loader.get_df()
  data = data.dropna()

  start_date_key = data.index[0].strftime('%Y-%m-%d %H:%M:%S')
  end_date_key = data.index[-1].strftime('%Y-%m-%d %H:%M:%S')

  for i in range(len(data)):
    row = data.iloc[i]
    date_key = row.name.strftime('%Y-%m-%d %H:%M:%S')
    
    # Prepare data in correct format
    candle_data = {
      'date': date_key,
      'open': float(row['Open']),
      'high': float(row['High']),
      'low': float(row['Low']),
      'close': float(row['Close']),
      'volume': float(row['Volume']),
      'trade_position': ""
    }
    
    save_position_to_firebase(
      MODEL_NAME, 
      candle_data, 
      MODEL_TICKER, 
      start_date_key,
      end_date_key
    )

  return data

if __name__ == "__main__":
  LSTM_Strategy_A_Selection()
  # pass
  # make_predictions_on_next_data()
  # print(backtest_calculate_profit())
  # for i in range(5):
  #   profit = backtest_calculate_profit(lagging_periods=i)
  #   print(f"Lagging periods: {i}, Profit: {profit * 100}")
  # load_history_data()
  # pass
  # for i in range(5):
  #   profit = backtest_calculate_profit(lagging_periods=i)

