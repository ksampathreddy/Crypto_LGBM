import pandas as pd
import numpy as np
import os
import time
from datetime import timedelta

def calculate_gann_f1_swing(df_4h):
    """
    Implements the PineScript Gann F1 Swing logic.
    Returns a dictionary mapping 4h timestamp to bias.
    """
    n = len(df_4h)
    if n == 0:
        return {}

    # Initialize F0 and F1 arrays with size 5
    first_row = df_4h.iloc[0]
    first_time = int(first_row['timestamp'].value // 10**6)  # Unix ms
    first_close = float(first_row['close'])

    highPrev = float(first_row['high'])
    lowPrev = float(first_row['low'])

    arrayXF0 = [first_time] * 5
    arrayYF0 = [first_close] * 5
    arrayXF1 = [first_time] * 5
    arrayYF1 = [first_close] * 5

    bias_map = {}
    
    # First bar is NEUTRAL
    bias_map[first_row['timestamp']] = "NEUTRAL"

    def f_CalculateFn1(pointX, pointY, arrayXn, arrayYn, arrayXFn1, arrayYFn1):
        resultdraw = 0
        yfn1_0 = arrayYFn1[0]
        yfn1_1 = arrayYFn1[1]

        yn_0 = arrayYn[0]
        yn_1 = arrayYn[1]
        yn_2 = arrayYn[2]
        yn_3 = arrayYn[3]

        # OSB pha dinh/day
        if (yfn1_0 >= yfn1_1 and yn_0 < yfn1_1) or (yfn1_0 <= yfn1_1 and yn_0 > yfn1_1):
            arrayXFn1.insert(0, pointX)
            arrayYFn1.insert(0, pointY)
            resultdraw = 1
        # Dao chieu sang giam
        elif (yfn1_0 >= yfn1_1 and (yn_0 < yn_1 and yn_0 < yn_2 and yn_1 < yn_3) and yn_2 < yn_3):
            arrayXFn1.insert(0, pointX)
            arrayYFn1.insert(0, pointY)
            resultdraw = 1
        # Dao chieu sang tang
        elif (yfn1_0 <= yfn1_1 and (yn_0 > yn_1 and yn_0 > yn_2 and yn_1 > yn_3) and yn_2 > yn_3):
            arrayXFn1.insert(0, pointX)
            arrayYFn1.insert(0, pointY)
            resultdraw = 1
        # Tiep tuc tang
        elif (yfn1_0 >= yfn1_1 and pointY >= yfn1_0 and 
              (pointY >= yfn1_0 or (yn_0 > yn_2 and yn_2 > yn_1) or (yn_0 > yn_1 and yn_1 > yn_2 and yn_2 > yn_3))):
            arrayXFn1[0] = pointX
            arrayYFn1[0] = pointY
            resultdraw = 2
        # Tiep tuc giam
        elif (yfn1_0 <= yfn1_1 and pointY <= yfn1_0 and 
              (pointY <= yfn1_0 or (yn_0 < yn_2 and yn_2 < yn_1) or (yn_0 < yn_1 and yn_1 < yn_2 and yn_2 < yn_3))):
            arrayXFn1[0] = pointX
            arrayYFn1[0] = pointY
            resultdraw = 2

        return resultdraw

    def f_CalculateAndDrawFn1(pointX, pointY):
        arrayXF0.insert(0, pointX)
        arrayYF0.insert(0, pointY)
        f_CalculateFn1(pointX, pointY, arrayXF0, arrayYF0, arrayXF1, arrayYF1)

    def f_CalculateAndDraw(pointX, pointY1, pointY2):
        if (arrayYF0[0] > pointY1 and arrayYF0[0] > pointY2) or (arrayYF0[0] < pointY1 and arrayYF0[0] < pointY2):
            f_CalculateAndDrawFn1(pointX, arrayYF0[1])
        f_CalculateAndDrawFn1(pointX, pointY1)
        f_CalculateAndDrawFn1(pointX, pointY2)

    for i in range(1, n):
        row = df_4h.iloc[i]
        curr_high = float(row['high'])
        curr_low = float(row['low'])
        curr_open = float(row['open'])
        curr_close = float(row['close'])
        curr_time = int(row['timestamp'].value // 10**6)

        prev_highPrev = highPrev
        prev_lowPrev = lowPrev

        if curr_high > prev_highPrev and curr_low > prev_lowPrev:
            f_CalculateAndDraw(curr_time, curr_low, curr_high)
            highPrev = curr_high
            lowPrev = curr_low
        elif curr_high < prev_highPrev and curr_low < prev_lowPrev:
            f_CalculateAndDraw(curr_time, curr_high, curr_low)
            highPrev = curr_high
            lowPrev = curr_low
        elif (curr_high >= prev_highPrev and curr_low < prev_lowPrev) or (curr_high > prev_highPrev and curr_low <= prev_lowPrev):
            if curr_close > curr_open:
                f_CalculateAndDraw(curr_time, curr_low, curr_high)
            else:
                f_CalculateAndDraw(curr_time, curr_high, curr_low)
            highPrev = curr_high
            lowPrev = curr_low
        elif curr_high <= prev_highPrev and curr_low >= prev_lowPrev:
            highPrev = prev_highPrev
            lowPrev = prev_lowPrev

        # Get swing variables
        y0 = arrayYF1[0]
        y1 = arrayYF1[1]
        y2 = arrayYF1[2]
        y3 = arrayYF1[3]
        y4 = arrayYF1[4]

        if y0 >= y1:
            direction = "UP"
            unconf = y0
            cl1 = y1
            ch1 = y2
            cl2 = y3
            ch2 = y4
        else:
            direction = "DOWN"
            unconf = y0
            ch1 = y1
            cl1 = y2
            ch2 = y3
            cl2 = y4

        is_hh = ch1 > ch2
        is_hl = cl1 > cl2
        is_lh = ch1 < ch2
        is_ll = cl1 < cl2

        bias = "NEUTRAL"

        if direction == "DOWN":
            if is_hh:
                bias = "LONG"
            if is_lh:
                bias = "SHORT"
        elif direction == "UP":
            if is_hl:
                bias = "LONG"
            if is_ll:
                bias = "SHORT"

        # Override with unconfirmed extremes
        if direction == "UP" and unconf > ch1:
            bias = "LONG"
        elif direction == "DOWN" and unconf < cl1:
            bias = "SHORT"

        bias_map[row['timestamp']] = bias

    return bias_map

def run_backtest_qc(symbol, df_1m, bias_map, pdh_pdl_map):
    """
    Simulates trades using concurrent positions matching the QC model.
    """
    active_positions = []
    is_armed = True
    entries_today = 0
    current_day = None
    
    trades = []
    
    cols = list(df_1m.columns)
    idx_timestamp = cols.index('timestamp') + 1
    idx_open = cols.index('open') + 1
    idx_high = cols.index('high') + 1
    idx_low = cols.index('low') + 1
    idx_close = cols.index('close') + 1
    idx_active_bias = cols.index('active_bias') + 1
    idx_date = cols.index('date') + 1
    idx_pdh = cols.index('PDH') + 1
    idx_pdl = cols.index('PDL') + 1
    
    prev_close = None
    
    for row in df_1m.itertuples():
        t = row[idx_timestamp]
        o = row[idx_open]
        h = row[idx_high]
        l = row[idx_low]
        c = row[idx_close]
        bias = row[idx_active_bias]
        date = row[idx_date]
        pdh = row[idx_pdh]
        pdl = row[idx_pdl]
        
        # Day rollover logic
        if current_day != date:
            current_day = date
            entries_today = 0
            is_armed = True
            
        if prev_close is None:
            prev_close = c
            continue
            
        # 1. Update active trades
        still_active = []
        for pos in active_positions:
            exits = []
            entry_price = pos['entry_price']
            sl = pos['sl']
            tp1 = pos['tp1']
            tp2 = pos['tp2']
            
            # Check FLIP exit
            is_flip = (pos['entry_time'].date() == date) and (
                (pos['type'] == 'LONG' and bias == 'SHORT') or
                (pos['type'] == 'SHORT' and bias == 'LONG')
            )
            
            if is_flip:
                if pos['lot1_active']:
                    exits.append(('lot1', o, 'FLIP'))
                    pos['lot1_active'] = False
                if pos['lot2_active']:
                    exits.append(('lot2', o, 'FLIP'))
                    pos['lot2_active'] = False
                is_armed = True
            elif pos['type'] == 'LONG':
                if pos['lot1_active']:
                    if o <= sl:
                        exits.append(('lot1', o, 'SL'))
                        exits.append(('lot2', o, 'SL'))
                        pos['lot1_active'] = False
                        pos['lot2_active'] = False
                    elif l <= sl:
                        exits.append(('lot1', sl, 'SL'))
                        exits.append(('lot2', sl, 'SL'))
                        pos['lot1_active'] = False
                        pos['lot2_active'] = False
                    elif o >= tp1:
                        exits.append(('lot1', o, 'TP1'))
                        pos['lot1_active'] = False
                        pos['sl'] = entry_price
                        if o >= tp2:
                            exits.append(('lot2', o, 'TP2'))
                            pos['lot2_active'] = False
                        elif l <= entry_price:
                            exits.append(('lot2', entry_price, 'BE'))
                            pos['lot2_active'] = False
                        elif h >= tp2:
                            exits.append(('lot2', tp2, 'TP2'))
                            pos['lot2_active'] = False
                    elif h >= tp1:
                        exits.append(('lot1', tp1, 'TP1'))
                        pos['lot1_active'] = False
                        pos['sl'] = entry_price
                        if l <= entry_price:
                            exits.append(('lot2', entry_price, 'BE'))
                            pos['lot2_active'] = False
                        elif h >= tp2:
                            exits.append(('lot2', tp2, 'TP2'))
                            pos['lot2_active'] = False
                else:
                    sl_be = pos['sl']
                    if o <= sl_be:
                        exits.append(('lot2', o, 'BE'))
                        pos['lot2_active'] = False
                    elif o >= tp2:
                        exits.append(('lot2', o, 'TP2'))
                        pos['lot2_active'] = False
                    elif l <= sl_be:
                        exits.append(('lot2', sl_be, 'BE'))
                        pos['lot2_active'] = False
                    elif h >= tp2:
                        exits.append(('lot2', tp2, 'TP2'))
                        pos['lot2_active'] = False
            else: # SHORT
                if pos['lot1_active']:
                    if o >= sl:
                        exits.append(('lot1', o, 'SL'))
                        exits.append(('lot2', o, 'SL'))
                        pos['lot1_active'] = False
                        pos['lot2_active'] = False
                    elif h >= sl:
                        exits.append(('lot1', sl, 'SL'))
                        exits.append(('lot2', sl, 'SL'))
                        pos['lot1_active'] = False
                        pos['lot2_active'] = False
                    elif o <= tp1:
                        exits.append(('lot1', o, 'TP1'))
                        pos['lot1_active'] = False
                        pos['sl'] = entry_price
                        if o <= tp2:
                            exits.append(('lot2', o, 'TP2'))
                            pos['lot2_active'] = False
                        elif h >= entry_price:
                            exits.append(('lot2', entry_price, 'BE'))
                            pos['lot2_active'] = False
                        elif l <= tp2:
                            exits.append(('lot2', tp2, 'TP2'))
                            pos['lot2_active'] = False
                    elif l <= tp1:
                        exits.append(('lot1', tp1, 'TP1'))
                        pos['lot1_active'] = False
                        pos['sl'] = entry_price
                        if h >= entry_price:
                            exits.append(('lot2', entry_price, 'BE'))
                            pos['lot2_active'] = False
                        elif l <= tp2:
                            exits.append(('lot2', tp2, 'TP2'))
                            pos['lot2_active'] = False
                else:
                    sl_be = pos['sl']
                    if o >= sl_be:
                        exits.append(('lot2', o, 'BE'))
                        pos['lot2_active'] = False
                    elif o <= tp2:
                        exits.append(('lot2', o, 'TP2'))
                        pos['lot2_active'] = False
                    elif h >= sl_be:
                        exits.append(('lot2', sl_be, 'BE'))
                        pos['lot2_active'] = False
                    elif l <= tp2:
                        exits.append(('lot2', tp2, 'TP2'))
                        pos['lot2_active'] = False
            
            # Process exits
            if exits:
                for lot_name, exit_px, exit_type in exits:
                    if lot_name == 'lot1':
                        pos['exit_time_lot1'] = t
                        pos['exit_price_lot1'] = exit_px
                        pos['exit_type_lot1'] = exit_type
                    elif lot_name == 'lot2':
                        pos['exit_time_lot2'] = t
                        pos['exit_price_lot2'] = exit_px
                        pos['exit_type_lot2'] = exit_type
                
                # Check if fully exited
                if not pos['lot2_active']:
                    trades.append(pos)
                else:
                    still_active.append(pos)
            else:
                still_active.append(pos)
        active_positions = still_active
        
        # 2. Re-arming check
        if not is_armed:
            if bias == "LONG":
                if c < pdh:
                    is_armed = True
            elif bias == "SHORT":
                if c > pdl:
                    is_armed = True
                    
        # 3. Entries check
        if is_armed and entries_today < 5:
            # Check LONG entry
            if bias == "LONG" and prev_close < pdh and h >= pdh:
                entry_price = max(o, pdh)
                sl = pdl
                risk = entry_price - sl
                if risk > 0:
                    tp1 = entry_price + risk
                    tp2 = entry_price + 3 * risk
                    new_pos = {
                        'symbol': symbol,
                        'type': 'LONG',
                        'entry_time': t,
                        'entry_price': entry_price,
                        'sl': sl,
                        'risk': risk,
                        'tp1': tp1,
                        'tp2': tp2,
                        'lot1_active': True,
                        'lot2_active': True
                    }
                    active_positions.append(new_pos)
                    is_armed = False
                    entries_today += 1
            # Check SHORT entry
            elif bias == "SHORT" and prev_close > pdl and l <= pdl:
                entry_price = min(o, pdl)
                sl = pdh
                risk = sl - entry_price
                if risk > 0:
                    tp1 = entry_price - risk
                    tp2 = entry_price - 3 * risk
                    new_pos = {
                        'symbol': symbol,
                        'type': 'SHORT',
                        'entry_time': t,
                        'entry_price': entry_price,
                        'sl': sl,
                        'risk': risk,
                        'tp1': tp1,
                        'tp2': tp2,
                        'lot1_active': True,
                        'lot2_active': True
                    }
                    active_positions.append(new_pos)
                    is_armed = False
                    entries_today += 1
                    
        prev_close = c
        
    return trades

def format_trades_to_qc(symbol, trades_list):
    """
    Formats the list of trade dicts into the exact QC CSV schema, sorted by entry_time.
    """
    formatted_rows = []
    trade_id_counter = 0
    
    for pos in trades_list:
        entry_time_str = pos['entry_time'].strftime('%Y-%m-%dT%H:%M:%SZ')
        
        # Row 1 (Lot 1)
        exit_time_lot1_str = pos['exit_time_lot1'].strftime('%Y-%m-%dT%H:%M:%SZ')
        exit_px_lot1 = pos['exit_price_lot1']
        exit_type_lot1 = pos['exit_type_lot1']
        
        risk = pos['risk']
        quantity = 50.0 / risk
        fees_lot1 = quantity * (pos['entry_price'] + exit_px_lot1) * 0.0003
        
        if exit_type_lot1 == 'SL':
            pnl_gross_lot1 = -50.0
            exit_reason_lot1 = 'sl'
            trade_type_lot1 = 'leg1'
            exit_fill_type_lot1 = 'taker'
        elif exit_type_lot1 == 'FLIP':
            if pos['type'] == 'LONG':
                pnl_gross_lot1 = (exit_px_lot1 - pos['entry_price']) * quantity
            else:
                pnl_gross_lot1 = (pos['entry_price'] - exit_px_lot1) * quantity
            exit_reason_lot1 = 'flip'
            trade_type_lot1 = 'leg1'
            exit_fill_type_lot1 = 'taker'
        else: # TP1
            pnl_gross_lot1 = 50.0
            exit_reason_lot1 = 'tp'
            trade_type_lot1 = 'tp1'
            exit_fill_type_lot1 = 'maker'
            
        pnl_net_lot1 = pnl_gross_lot1 - fees_lot1
        r_multiple_lot1 = pnl_net_lot1 / 50.0
        bars_held_lot1 = int((pos['exit_time_lot1'] - pos['entry_time']).total_seconds() / 60)
        
        row1 = {
            'trade_id': 0, # Will be set sequentially after sorting
            'symbol': symbol,
            'direction': pos['type'].lower(),
            'entry_time': entry_time_str,
            'exit_time': exit_time_lot1_str,
            'entry_price': pos['entry_price'],
            'exit_price': exit_px_lot1,
            'sl_price': pos['sl'],
            'tp_price': pos['tp1'],
            'quantity': quantity,
            'exit_reason': exit_reason_lot1,
            'max_run_up': 0,
            'max_run_down': 0,
            'pnl_gross': pnl_gross_lot1,
            'pnl_net': pnl_net_lot1,
            'fees': fees_lot1,
            'slippage': 0,
            'r_multiple': r_multiple_lot1,
            'bars_held': bars_held_lot1,
            'trade_type': trade_type_lot1,
            'entry_fill_type': 'taker',
            'exit_fill_type': exit_fill_type_lot1,
            'Reason': np.nan
        }
        formatted_rows.append(row1)
        
        # Row 2 (Lot 2)
        exit_time_lot2_str = pos['exit_time_lot2'].strftime('%Y-%m-%dT%H:%M:%SZ')
        exit_px_lot2 = pos['exit_price_lot2']
        exit_type_lot2 = pos['exit_type_lot2']
        fees_lot2 = quantity * (pos['entry_price'] + exit_px_lot2) * 0.0003
        
        if exit_type_lot2 == 'SL':
            pnl_gross_lot2 = -50.0
            exit_reason_lot2 = 'sl'
            trade_type_lot2 = 'leg2'
            exit_fill_type_lot2 = 'taker'
        elif exit_type_lot2 == 'BE':
            pnl_gross_lot2 = 0.0
            exit_reason_lot2 = 'sl'
            trade_type_lot2 = 'runner'
            exit_fill_type_lot2 = 'taker'
        elif exit_type_lot2 == 'FLIP':
            if pos['type'] == 'LONG':
                pnl_gross_lot2 = (exit_px_lot2 - pos['entry_price']) * quantity
            else:
                pnl_gross_lot2 = (pos['entry_price'] - exit_px_lot2) * quantity
            exit_reason_lot2 = 'flip'
            trade_type_lot2 = 'runner'
            exit_fill_type_lot2 = 'taker'
        else: # TP2
            pnl_gross_lot2 = 150.0
            exit_reason_lot2 = 'tp'
            trade_type_lot2 = 'tp2'
            exit_fill_type_lot2 = 'maker'
            
        pnl_net_lot2 = pnl_gross_lot2 - fees_lot2
        r_multiple_lot2 = pnl_net_lot2 / 50.0
        bars_held_lot2 = int((pos['exit_time_lot2'] - pos['entry_time']).total_seconds() / 60)
        
        row2 = {
            'trade_id': 0, # Will be set sequentially after sorting
            'symbol': symbol,
            'direction': pos['type'].lower(),
            'entry_time': entry_time_str,
            'exit_time': exit_time_lot2_str,
            'entry_price': pos['entry_price'],
            'exit_price': exit_px_lot2,
            'sl_price': pos['sl'],
            'tp_price': pos['tp1'],
            'quantity': quantity,
            'exit_reason': exit_reason_lot2,
            'max_run_up': 0,
            'max_run_down': 0,
            'pnl_gross': pnl_gross_lot2,
            'pnl_net': pnl_net_lot2,
            'fees': fees_lot2,
            'slippage': 0,
            'r_multiple': r_multiple_lot2,
            'bars_held': bars_held_lot2,
            'trade_type': trade_type_lot2,
            'entry_fill_type': 'taker',
            'exit_fill_type': exit_fill_type_lot2,
            'Reason': np.nan
        }
        formatted_rows.append(row2)

    df_out = pd.DataFrame(formatted_rows)
    if len(df_out) > 0:
        # Stable sort by entry_time so that leg1/tp1 and leg2/runner/tp2 remain grouped
        df_out['temp_entry'] = pd.to_datetime(df_out['entry_time'])
        df_out.sort_values('temp_entry', kind='stable', inplace=True)
        df_out.drop(columns=['temp_entry'], inplace=True)
        df_out.reset_index(drop=True, inplace=True)
        # Update trade_id sequentially
        df_out['trade_id'] = range(len(df_out))
        
    return df_out

def process_symbol(filename):
    symbol = os.path.basename(filename).split('_')[0]
    
    print(f"[{symbol}] Running backtest simulation...")
    df = pd.read_csv(filename)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # 4h aggregation
    df['floor_4h'] = df['timestamp'].dt.floor('4h')
    df_4h = df.groupby('floor_4h').agg({
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last'
    }).reset_index().rename(columns={'floor_4h': 'timestamp'})
    df_4h.sort_values('timestamp', inplace=True)
    df_4h.reset_index(drop=True, inplace=True)
    
    # Gann swings
    bias_map = calculate_gann_f1_swing(df_4h)
    
    # Daily ranges
    df['date'] = df['timestamp'].dt.date
    df_daily = df.groupby('date').agg({
        'high': 'max',
        'low': 'min'
    }).reset_index().sort_values('date').reset_index(drop=True)
    
    pdh_pdl_map = {}
    for i in range(1, len(df_daily)):
        curr_date = df_daily.loc[i, 'date']
        prev_row = df_daily.loc[i - 1]
        pdh_pdl_map[curr_date] = (prev_row['high'], prev_row['low'])
        
    # Map variables
    df['target_4h'] = df['floor_4h'] - pd.Timedelta(hours=4)
    df['active_bias'] = df['target_4h'].map(bias_map).fillna("NEUTRAL")
    
    df['pdh_pdl'] = df['date'].map(pdh_pdl_map)
    df = df[df['pdh_pdl'].notna()].copy()
    df['PDH'] = df['pdh_pdl'].apply(lambda x: x[0])
    df['PDL'] = df['pdh_pdl'].apply(lambda x: x[1])
    df.drop(columns=['pdh_pdl'], inplace=True)
    df.sort_values('timestamp', inplace=True)
    
    trades_list = run_backtest_qc(symbol, df, bias_map, pdh_pdl_map)
    trades_df = format_trades_to_qc(symbol, trades_list)
    
    trades_df.to_csv(f"trades/{symbol}_trades.csv", index=False)
    print(f"[{symbol}] Completed backtest simulation. Found {len(trades_df)} rows of trades.")
    
    # Print metrics
    if len(trades_df) > 0:
        total_trades = len(trades_df)
        wins = trades_df[trades_df['r_multiple'] > 0]
        win_rate = len(wins) / total_trades * 100
        total_r = trades_df['r_multiple'].sum()
        
        gross_profit = trades_df[trades_df['r_multiple'] > 0]['r_multiple'].sum()
        gross_loss = abs(trades_df[trades_df['r_multiple'] < 0]['r_multiple'].sum())
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else np.inf
        
        print(f"\n===== {symbol} BACKTEST RESULTS =====")
        print(f"Total Trades:  {total_trades}")
        print(f"Win Rate:      {win_rate:.2f}%")
        print(f"Net Profit (R):{total_r:.2f}R")
        print(f"Profit Factor: {profit_factor:.2f}")
        print("=====================================\n")
        
    return trades_df

if __name__ == '__main__':
    csv_files = ['1000PEPEUSDT_1m.csv', 'BNBUSDT_1m.csv', 'SOLUSDT_1m.csv']
    all_summary = []
    
    for f in csv_files:
        if os.path.exists(f):
            trades = process_symbol(f)
            if len(trades) > 0:
                total_trades = len(trades)
                wins = trades[trades['r_multiple'] > 0]
                win_rate = len(wins) / total_trades * 100
                total_r = trades['r_multiple'].sum()
                gross_profit = trades[trades['r_multiple'] > 0]['r_multiple'].sum()
                gross_loss = abs(trades[trades['r_multiple'] < 0]['r_multiple'].sum())
                profit_factor = gross_profit / gross_loss if gross_loss > 0 else np.inf
                all_summary.append({
                    'Symbol': f.split('_')[0],
                    'Total Trades': total_trades,
                    'Win Rate (%)': f"{win_rate:.2f}%",
                    'Net Profit (R)': f"{total_r:.2f}R",
                    'Profit Factor': f"{profit_factor:.2f}"
                })
        else:
            print(f"File {f} not found.")
            
    if all_summary:
        summary_df = pd.DataFrame(all_summary)
        print("\n===== ALL SYMBOLS SUMMARY =====")
        print(summary_df.to_string(index=False))
        print("===============================\n")
        summary_df.to_csv("backtest_summary.csv", index=False)
