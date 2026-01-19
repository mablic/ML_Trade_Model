import sys
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from datetime import datetime, timedelta
import logging

# Add lib directory to path
sys.path.insert(0, str(Path(__file__).parent))

from firebase_init import db

# Configure logging
logger = logging.getLogger(__name__)

def create_strategy_collection(strategy_name: str, ticker: str, start_date: str, end_date: str):
    """
    Create a new strategy document in Firestore
    """
    try:
        strategy_data = {
            'ticker': ticker,
            'start_date': start_date,
            'end_date': end_date,
            'current_position': 0.0,
            'entry_price': 0.0,
            'running_pnl': 0.0,
            'realized_pnl': 0.0,
            'trade_size': 1.0,
            'data': {},
            'history_trades': {},
            'params': {},
            'initial_balance': 100000.0
        }
        return strategy_data
        
    except Exception as e:
        return False


def create_data_collection(data: dict):
    try:
        data_collection = {
            'date': data['date'],
            'open': data['open'],
            'high': data['high'],
            'low': data['low'],
            'close': data['close'],
            'volume': data['volume'],
            'trade_position': data['trade_position']
        }
        return data_collection
    except Exception as e:
        return False

def get_strategy_collection(strategy_name: str):
    """
    Get a strategy document from Firestore
    """
    try:
        doc = db.collection('positions').document(strategy_name).get()
        
        if doc.exists:
            data = doc.to_dict()
            return data
        else:
            return None
        
    except Exception as e:
        return None

def save_position_to_firebase(strategy_name: str, data: dict, ticker: str, start_date: str, end_date: str):
    try:
        logger.info(f"🔥 save_position_to_firebase called: strategy={strategy_name}, ticker={ticker}, date={data.get('date', 'N/A')}")
        firebase_collection = get_strategy_collection(strategy_name)
        if firebase_collection:
            logger.info(f"📄 Found existing collection for {strategy_name}")
            if firebase_collection['end_date'] <= end_date:
                collection_data = create_data_collection(data)

                running_pnl = firebase_collection['running_pnl'] if firebase_collection['running_pnl'] != '' else 0.0
                realized_pnl = firebase_collection['realized_pnl'] if firebase_collection['realized_pnl'] != '' else 0.0
                current_position = firebase_collection['current_position'] if firebase_collection['current_position'] != '' else ''
                entry_price = firebase_collection['entry_price'] if firebase_collection['entry_price'] != '' else 0
                history_trades = firebase_collection['history_trades']
                trade_size = firebase_collection['trade_size'] if firebase_collection['trade_size'] != 0 else 1.0

                if firebase_collection['current_position'] == 'BUY':
                    if data['trade_position'] == 'SELL':
                        trade_pnl = (data['close'] - entry_price) * trade_size
                        realized_pnl += trade_pnl
                        running_pnl = 0.0
                        current_position = 0.0
                        entry_price = 0.0

                        # update history_trades
                        # IMPORTANT: Save trade_pnl (individual trade PnL), not realized_pnl (cumulative total)
                        history_trades[collection_data['date']] = {
                            'date': collection_data['date'],
                            'trade_position': 'SELL',
                            'price': data['close'],
                            'realized_pnl': trade_pnl  # Save individual trade PnL, not cumulative
                        }

                    elif current_position != 0:
                        running_pnl = (data['close'] - entry_price) * trade_size
                        collection_data['trade_position'] = ''
                else:
                    if data['trade_position'] == 'BUY':
                        running_pnl = 0.0
                        current_position = 'BUY'
                        entry_price = data['close']
                        history_trades[collection_data['date']] = {
                            'date': collection_data['date'],
                            'trade_position': 'BUY',
                            'price': data['close'],
                            'realized_pnl': 0.0
                        }
                    elif current_position != 0:
                        running_pnl = (data['close'] - entry_price) * trade_size
                        collection_data['trade_position'] = ''
                db.collection('positions').document(strategy_name).update({
                    'end_date': end_date,
                    'current_position': current_position,
                    'entry_price': entry_price,
                    'running_pnl': running_pnl,
                    'realized_pnl': realized_pnl,
                    'history_trades': history_trades
                })
                
                # Get existing data to check size and clean if needed
                existing_data = firebase_collection.get('data', {})
                
                # Check if data size exceeds 900 entries, if so remove oldest 200
                CLEANUP_THRESHOLD = 900
                CLEANUP_COUNT = 200
                
                if len(existing_data) >= CLEANUP_THRESHOLD:
                    logger.info(f"🧹 Data size ({len(existing_data)}) exceeds threshold ({CLEANUP_THRESHOLD}), cleaning oldest {CLEANUP_COUNT} entries...")
                    # Sort dates (oldest first) and remove first 200
                    sorted_dates = sorted(existing_data.keys())
                    dates_to_remove = sorted_dates[:CLEANUP_COUNT]
                    for date_key in dates_to_remove:
                        del existing_data[date_key]
                    logger.info(f"✅ Removed {len(dates_to_remove)} oldest entries. Remaining: {len(existing_data)}")
                
                # Add new entry
                existing_data[collection_data['date']] = collection_data
                
                # Update with cleaned data
                db.collection('positions').document(strategy_name).update({
                    'data': existing_data
                })
                logger.info(f"✅ Successfully updated existing collection for {strategy_name}")
                return True

        else:
            logger.info(f"📝 Creating new collection for {strategy_name}")
            data_collection = create_data_collection(data)
            collection_data = create_strategy_collection(strategy_name, ticker, start_date, end_date)

            db.collection('positions').document(strategy_name).set(collection_data)
            db.collection('positions').document(strategy_name).set({
                'data': {
                    data_collection['date']: data_collection
                }
            }, merge=True)
            logger.info(f"✅ Successfully created new collection for {strategy_name}")
            return True

    except Exception as e:
        logger.error(f"❌ Error saving to Firebase for {strategy_name}: {str(e)}", exc_info=True)
        return False


def save_model_params_to_firebase(strategy_name: str, model_params: dict):
    try:
        db.collection('positions').document(strategy_name).set({"params": model_params}, merge=True)
        return True
    except Exception as e:
        return False

def get_model_params_from_firebase(strategy_name: str):
    try:
        doc = db.collection('positions').document(strategy_name).get()
        if doc.exists:
            params_dict = doc.to_dict().get('params', {})
            params_values = list(params_dict.values())
            return params_values
        else:
            return None
    except Exception as e:
        return None

if __name__ == '__main__':

    model_params = {
        'params1': '10,20,10',
        'params2': '10,20,10',
        'params3': '10,20,10'
    }

    for param in model_params:
        save_model_params_to_firebase('LSTM_Strategy_A_AAPL', {param: model_params[param]})

    # Mock APPLE stock data with 15-minute intervals
    # base_price = 277.00
    # base_date = datetime(2025, 12, 26, 9, 0)  # Start from Dec 20, 9:30 AM
    
    # mock_candles = [
    #     # Candle 1: BUY signal - uptrend starts
    #     {'open': 275.00, 'high': 276.20, 'low': 274.80, 'close': 275.95, 'volume': 2100000, 'trade_position': 'BUY'},
    #     # Candle 2: continues up
    #     {'open': 275.95, 'high': 277.30, 'low': 275.80, 'close': 276.85, 'volume': 1950000, 'trade_position': ''},
    #     # Candle 3: small pullback
    #     {'open': 276.85, 'high': 277.10, 'low': 276.20, 'close': 276.50, 'volume': 1800000, 'trade_position': ''},
    #     # Candle 4: continues up
    #     {'open': 276.50, 'high': 278.00, 'low': 276.40, 'close': 277.75, 'volume': 2250000, 'trade_position': ''},
    #     # Candle 5: peak
    #     {'open': 277.75, 'high': 278.50, 'low': 277.50, 'close': 278.20, 'volume': 2400000, 'trade_position': ''},
    #     # Candle 6: SELL signal - downtrend starts
    #     {'open': 278.20, 'high': 278.30, 'low': 277.00, 'close': 277.10, 'volume': 2600000, 'trade_position': 'SELL'},
    #     # Candle 7: continues down
    #     {'open': 277.10, 'high': 277.30, 'low': 276.00, 'close': 276.40, 'volume': 2300000, 'trade_position': ''},
    #     # Candle 8: further down
    #     {'open': 276.40, 'high': 276.50, 'low': 275.10, 'close': 275.50, 'volume': 2100000, 'trade_position': ''},
    #     # Candle 9: stabilizing
    #     {'open': 275.50, 'high': 276.00, 'low': 275.00, 'close': 275.70, 'volume': 1900000, 'trade_position': ''},
    #     # Candle 10: BUY again - uptrend resumes
    #     {'open': 275.70, 'high': 277.00, 'low': 275.50, 'close': 276.80, 'volume': 2200000, 'trade_position': 'BUY'},
    #     # Candle 11: strong up
    #     {'open': 276.80, 'high': 278.50, 'low': 276.70, 'close': 277.95, 'volume': 2500000, 'trade_position': ''},
    #     # Candle 12: consolidation
    #     {'open': 277.95, 'high': 278.20, 'low': 277.50, 'close': 277.80, 'volume': 1800000, 'trade_position': ''},
    #     # Candle 13: continues up
    #     {'open': 277.80, 'high': 279.00, 'low': 277.60, 'close': 278.50, 'volume': 2350000, 'trade_position': ''},
    #     # Candle 14: SELL - taking profit
    #     {'open': 278.50, 'high': 278.80, 'low': 277.80, 'close': 278.10, 'volume': 2400000, 'trade_position': 'SELL'},
    #     # Candle 15: down
    #     {'open': 278.10, 'high': 278.20, 'low': 276.50, 'close': 276.80, 'volume': 2200000, 'trade_position': ''},
    # ]
    
    # # Save all candles with 15-minute intervals
    # for i, candle in enumerate(mock_candles):
    #     current_date = base_date + timedelta(minutes=15 * i)
    #     date_str = current_date.strftime('%Y-%m-%d %H:%M:%S')
        
    #     save_position_to_firebase(
    #         'LSTM_Strategy_A_AAPL',
    #         {
    #             'date': date_str,
    #             'open': candle['open'],
    #             'high': candle['high'],
    #             'low': candle['low'],
    #             'close': candle['close'],
    #             'volume': candle['volume'],
    #             'trade_position': candle['trade_position']
    #         },
    #         'AAPL',
    #         (base_date).strftime('%Y-%m-%d %H:%M:%S'),
    #         date_str
    #     )
    #     print(f"✅ Saved candle {i+1} at {date_str}")
    
    # print("\n✅ Mock data upload complete!")