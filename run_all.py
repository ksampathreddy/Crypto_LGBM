import pandas as pd
import requests
import urllib.parse
import os
import numpy as np
import tempfile
import argparse
from gann_swing_analysis import process_symbol

parser = argparse.ArgumentParser(description="Run Gann Swing backtests for all symbols")
parser.add_argument("--bias-mode", choices=["intraday_4h", "daily_snapshot"], default="intraday_4h",
                    help="Bias mode to use: 'intraday_4h' or 'daily_snapshot'")
args = parser.parse_args()
bias_mode = args.bias_mode

symbols = [
    "1000BONKUSDT_1m", "1000PEPEUSDT_1m", "1000SHIBUSDT_1m", "AAVEUSDT_1m", 
    "ADAUSDT_1m", "AVAXUSDT_1m", "BNBUSDT_1m", "BTCUSDT_1m", "DOGEUSDT_1m", 
    "DOTUSDT_1m", "ENAUSDT_1m", "ETHUSDT_1m", "FETUSDT_1m", "FILUSDT_1m", 
    "GRTUSDT_1m", "HBARUSDT_1m", "HYPEUSDT_1m", "JUPUSDT_1m", "LINKUSDT_1m", 
    "LTCUSDT_1m", "MKRUSDT_1m", "MOODENGUSDT_1m", "ONDOUSDT_1m", "ORDIUSDT_1m", 
    "POLUSDT_1m", "RENDERUSDT_1m", "SOLUSDT_1m", "SUIUSDT_1m", "TAOUSDT_1m", 
    "TONUSDT_1m", "TRUMPUSDT_1m", "TRXUSDT_1m", "UNIUSDT_1m", "WIFUSDT_1m", 
    "XLMUSDT_1m", "XRPUSDT_1m"
]

all_summary = []
os.makedirs("trades", exist_ok=True)

for table in symbols:
    temp_filename = None
    try:
        print(f"\n[{table}] Fetching data from QuestDB...")
        query = f'select timestamp, first(open) open, max(high) high, min(low) low, last(close) close, first(volume) volume from "{table}" group by timestamp order by timestamp'
        url = 'http://localhost:9000/exp?query=' + urllib.parse.quote(query)
        
        # Download and store in temp file with table name prefix for process_symbol parsing
        with tempfile.NamedTemporaryFile(prefix=f"{table}_", suffix=".csv", delete=False) as temp_file:
            temp_filename = temp_file.name
            with requests.get(url, stream=True) as r:
                r.raise_for_status()
                for chunk in r.iter_content(chunk_size=8192):
                    temp_file.write(chunk)
                    
        print(f"[{table}] Running strategy in {bias_mode} mode...")
        trades = process_symbol(temp_filename, bias_mode=bias_mode)
        
        if len(trades) > 0:
            total_trades = len(trades)
            wins = trades[trades['r_multiple'] > 0]
            win_rate = len(wins) / total_trades * 100
            total_r = trades['r_multiple'].sum()
            gross_profit = trades[trades['r_multiple'] > 0]['r_multiple'].sum()
            gross_loss = abs(trades[trades['r_multiple'] < 0]['r_multiple'].sum())
            profit_factor = gross_profit / gross_loss if gross_loss > 0 else np.inf
            
            all_summary.append({
                'Symbol': table.split('_')[0],
                'Total Trades': total_trades,
                'Win Rate (%)': f"{win_rate:.2f}%",
                'Net Profit (R)': f"{total_r:.2f}R",
                'Profit Factor': f"{profit_factor:.2f}"
            })
            
    except Exception as e:
        print(f"[{table}] Error processing: {e}")
    finally:
        if temp_filename and os.path.exists(temp_filename):
            try:
                os.remove(temp_filename)
            except Exception as e:
                print(f"[{table}] Warning: Could not delete temp file: {e}")

if all_summary:
    summary_df = pd.DataFrame(all_summary)
    print(f"\n===== ALL SYMBOLS SUMMARY ({bias_mode}) =====")
    print(summary_df.to_string(index=False))
    print("===============================\n")
    summary_filename = "backtest_summary.csv" if bias_mode == "intraday_4h" else f"backtest_summary_{bias_mode}.csv"
    summary_df.to_csv(summary_filename, index=False)
    print(f"Summary saved to {summary_filename}")

