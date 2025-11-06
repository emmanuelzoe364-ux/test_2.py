import os
import time
from datetime import timedelta
import numpy as np
import pandas as pd
import yfinance as yf
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# --- Configuration & Setup ---
st.set_page_config(page_title="RSI-Cycle Realignment Signals (50/50 BTC+ETH)", layout="wide")
st.title("🔥 RSI-Cycle + Realignment Signals — 50/50 BTC / ETH")

# -----------------------
# Sidebar / user inputs
# -----------------------
st.sidebar.header("Settings")
# *** ADJUSTED DEFAULT VALUE HERE ***
period_days = st.sidebar.number_input("Fetch period (days)", min_value=7, max_value=365, value=30) 
interval = st.sidebar.selectbox("Interval", options=["15m","30m","1h"], index=0)
rsi_length = st.sidebar.number_input("RSI length", min_value=7, max_value=30, value=14)
ema_short = st.sidebar.number_input("EMA short (for trend)", min_value=5, max_value=30, value=14)
ema_long = st.sidebar.number_input("EMA long (for trend)", min_value=10, max_value=72, value=30)
smooth_window = st.sidebar.number_input("Smoothing window (bars) for 50/50", min_value=1, max_value=10, value=3)
cache_file = st.sidebar.text_input("Cache filename (Internal use only)", value="50_50_cache.csv") 
refresh = st.sidebar.number_input("Auto refresh (sec)", min_value=30, max_value=3600, value=300)
min_bars_after_cycle = st.sidebar.number_input("Max bars to look for re-alignment after cycle (0 = unlimited)", min_value=0, max_value=9999, value=0)

st.sidebar.markdown("---")
st.sidebar.markdown("RSI cycle rules: **rising** = cross up 29 → later cross up 71. **falling** = cross down 71 → later cross down 29.")
st.sidebar.markdown("Signals fire only after a completed cycle + cumulative dip/spike + reclaim while EMA alignment holds.")

# -----------------------
# Helper functions
# -----------------------

def rsi(series: pd.Series, length: int = 14) -> pd.Series:
    """Calculates the Relative Strength Index (RSI)."""
    delta = series.diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    ma_up = up.rolling(length, min_periods=1).mean()
    ma_down = down.rolling(length, min_periods=1).mean()
    # Using small epsilon to prevent ZeroDivisionError when ma_down is 0
    rs = ma_up / (ma_down + 1e-10) 
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.fillna(50)
    return rsi

# -----------------------
# 🚀 Data Fetching and Processing (Optimized with st.cache_data)
# -----------------------

@st.cache_data(ttl=timedelta(seconds=refresh))
def fetch_and_process_data(period_days: int, interval: str):
    """Fetches data from yfinance and performs initial 50/50 processing."""
    
    tickers = ["BTC-USD","ETH-USD"]
    period = f"{period_days}d"
    
    status_text = st.empty()
    status_text.info(f"Fetching {tickers} {interval} data for {period_days} days (using yfinance). Cache TTL: {refresh} seconds.")
    
    try:
        raw = yf.download(tickers, period=period, interval=interval, progress=False)['Close']
    except Exception as e:
        status_text.error(f"Failed to fetch data: {e}")
        return pd.DataFrame()

    if raw.empty:
        status_text.error("No data available after fetch. Check settings.")
        return pd.DataFrame()

    # Data cleaning and normalization
    raw = raw.ffill().bfill()
    
    # compute cumulative normalized series
    base_btc = raw['BTC-USD'].iloc[0]
    base_eth = raw['ETH-USD'].iloc[0]
    cum_btc = raw['BTC-USD'] / base_btc
    cum_eth = raw['ETH-USD'] / base_eth
    
    df = pd.DataFrame({
        'cum': 0.5 * (cum_btc + cum_eth),
        'btc_flow': cum_btc,
        'eth_flow': cum_eth
    }, index=raw.index)
    
    status_text.empty() # Clear the status message
    return df

# Fetch data using the cached function
df = fetch_and_process_data(period_days, interval)

if df.empty:
    st.stop()

# smoothing (visual)
if smooth_window > 1:
    df['cum_smooth'] = df['cum'].rolling(smooth_window, min_periods=1).mean()
else:
    df['cum_smooth'] = df['cum']

# -----------------------
# Indicators
# -----------------------
df['EMA_short'] = df['cum_smooth'].ewm(span=ema_short, adjust=False).mean()
df['EMA_long'] = df['cum_smooth'].ewm(span=ema_long, adjust=False).mean() 
df['RSI'] = rsi(df['cum_smooth'], length=rsi_length)

# -----------------------
# RSI cycles detection (state-machine)
# -----------------------
cycle_id = 0
in_cycle = False
cycle_type = None
cycle_start_idx = None
cycles = [] # list of dicts: id,type,start,end

df['cycle_id'] = np.nan
df['cycle_type'] = None
rsi_series = df['RSI']

# iterate rows sequentially
df_index_list = df.index.to_list() 

if len(df_index_list) > 1:
    prev_rsi = rsi_series.iloc[0]
    for idx in df_index_list[1:]:
        cur_rsi = rsi_series.loc[idx]
        
        # if not in cycle, detect cycle start
        if not in_cycle:
            # rising start: crosses up 29
            if (prev_rsi <= 29) and (cur_rsi > 29):
                in_cycle = True
                cycle_type = 'rising'
                cycle_start_idx = idx
                cycle_id += 1
            # falling start: crosses down 71
            elif (prev_rsi >= 71) and (cur_rsi < 71):
                in_cycle = True
                cycle_type = 'falling'
                cycle_start_idx = idx
                cycle_id += 1
        else:
            # if in rising cycle, look for end: cross above 71
            if cycle_type == 'rising' and (prev_rsi < 71) and (cur_rsi >= 71):
                # end cycle at cur idx
                cycles.append({'id': cycle_id, 'type': 'rising', 'start': cycle_start_idx, 'end': idx})
                # mark range
                df.loc[cycle_start_idx:idx, 'cycle_id'] = cycle_id
                df.loc[cycle_start_idx:idx, 'cycle_type'] = 'rising'
                in_cycle = False
                cycle_type = None
                cycle_start_idx = None
            # if in falling cycle, look for end: cross below 29
            elif cycle_type == 'falling' and (prev_rsi > 29) and (cur_rsi <= 29):
                cycles.append({'id': cycle_id, 'type': 'falling', 'start': cycle_start_idx, 'end': idx})
                df.loc[cycle_start_idx:idx, 'cycle_id'] = cycle_id
                df.loc[cycle_start_idx:idx, 'cycle_type'] = 'falling'
                in_cycle = False
                cycle_type = None
                cycle_start_idx = None
        prev_rsi = cur_rsi

# -----------------------
# Realignment detection after cycle ends
# -----------------------
df['signal'] = 0 # 1 buy, -1 sell
df['signal_reason'] = None

for c in cycles:
    end_idx = c['end']
    # determine search window start (one bar after end)
    search_idx_list = df.loc[end_idx:].index.to_list()
    if len(search_idx_list) <= 1:
        continue
    
    # optionally bound search by min_bars_after_cycle
    if min_bars_after_cycle > 0:
        search_idx_list = search_idx_list[:min_bars_after_cycle+1] 
    
    # boolean trackers
    dipped = False
    spiked = False
    
    if c['type'] == 'rising':
        # find first time cum_smooth crosses below EMA_long after end (dip)
        dip_idx = None
        reclaim_idx = None
        for t in search_idx_list[1:]:
            # dipped?
            if (not dipped) and (df.at[t, 'cum_smooth'] < df.at[t, 'EMA_long']):
                dipped = True
                dip_idx = t
            
            # if dipped, look for reclaim above EMA_long
            if dipped and (df.at[t, 'cum_smooth'] > df.at[t, 'EMA_long']):
                reclaim_idx = t
                
                # check EMAs alignment at reclaim
                if df.at[reclaim_idx, 'EMA_short'] > df.at[reclaim_idx, 'EMA_long']:
                    # set buy signal at reclaim index
                    df.at[reclaim_idx, 'signal'] = 1
                    df.at[reclaim_idx, 'signal_reason'] = f"Buy: end rising cycle {c['id']} dip@{dip_idx} reclaim@{reclaim_idx}"
                    break
                else:
                    # EMAs not aligned — stop search for this cycle
                    break
                    
    elif c['type'] == 'falling':
        spike_idx = None
        drop_idx = None
        for t in search_idx_list[1:]:
            if (not spiked) and (df.at[t, 'cum_smooth'] > df.at[t, 'EMA_long']):
                spiked = True
                spike_idx = t
            
            if spiked and (df.at[t, 'cum_smooth'] < df.at[t, 'EMA_long']):
                drop_idx = t
                
                if df.at[drop_idx, 'EMA_short'] < df.at[drop_idx, 'EMA_long']:
                    df.at[drop_idx, 'signal'] = -1
                    df.at[drop_idx, 'signal_reason'] = f"Sell: end falling cycle {c['id']} spike@{spike_idx} drop@{drop_idx}"
                    break
                else:
                    break

# -----------------------
# Plotting: main chart + RSI subplot with cycle shading
# -----------------------
fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.25], vertical_spacing=0.05,
                    specs=[[{"secondary_y": False}], [{"secondary_y": False}]])
# top: cumulative + EMAs
fig.add_trace(go.Scatter(x=df.index, y=df['cum_smooth'], mode='lines', name='50/50 (smoothed)', line=dict(color='blue')), row=1, col=1)
fig.add_trace(go.Scatter(x=df.index, y=df['EMA_short'], mode='lines', name=f'EMA {ema_short}', line=dict(color='orange')), row=1, col=1)
fig.add_trace(go.Scatter(x=df.index, y=df['EMA_long'], mode='lines', name=f'EMA {ema_long}', line=dict(color='red')), row=1, col=1)

# signals markers
buys = df[df['signal'] == 1]
sells = df[df['signal'] == -1]
if not buys.empty:
    fig.add_trace(go.Scatter(x=buys.index, y=buys['cum_smooth'], mode='markers', marker_symbol='triangle-up',
                             marker_color='green', marker_size=12, name='BUY', marker_line_width=1), row=1, col=1)
if not sells.empty:
    fig.add_trace(go.Scatter(x=sells.index, y=sells['cum_smooth'], mode='markers', marker_symbol='triangle-down',
                             marker_color='red', marker_size=12, name='SELL', marker_line_width=1), row=1, col=1)

# Cycle shading on price chart
for c in cycles:
    start = c['start']
    end = c['end']
    color = "rgba(0,255,0,0.06)" if c['type']=='rising' else "rgba(255,0,0,0.06)"
    fig.add_vrect(x0=start, x1=end, fillcolor=color, opacity=0.4, line_width=0, row=1, col=1)

# bottom: RSI
fig.add_trace(go.Scatter(x=df.index, y=df['RSI'], mode='lines', name=f'RSI({rsi_length})', line=dict(color='black')), row=2, col=1)
# add horizontal lines 29 & 71
fig.add_hline(y=29, line=dict(color='grey', dash='dash'), row=2, col=1)
fig.add_hline(y=71, line=dict(color='grey', dash='dash'), row=2, col=1)
fig.update_yaxes(range=[0, 100], row=2, col=1) # force RSI range

# Cycle shading on RSI subplot
for c in cycles:
    start = c['start']; end = c['end']
    color = "rgba(0,255,0,0.06)" if c['type']=='rising' else "rgba(255,0,0,0.06)"
    fig.add_vrect(x0=start, x1=end, fillcolor=color, opacity=0.3, line_width=0, row=2, col=1)

fig.update_layout(title="50/50 Cumulative + EMA Signals Dashboard",
                  xaxis=dict(rangeslider=dict(visible=False)), height=800, hovermode="x unified")
st.plotly_chart(fig, use_container_width=True)

# -----------------------
# Show table of signals and diagnostics
# -----------------------
st.markdown("### Signals and Diagnostics")
if df['signal'].abs().sum() == 0:
    st.info("No signals found in the selected period with current parameters. Try adjusting settings.")
else:
    sig_df = df[df['signal'] != 0][['cum_smooth','EMA_short','EMA_long','RSI','cycle_id','cycle_type','signal_reason','signal']]
    st.dataframe(sig_df.tail(50))

# small metrics
st.markdown("### Summary")
st.write(f"Total cycles detected: **{len(cycles)}**")
st.write(f"Total signals detected: **{int(df['signal'].abs().sum())}**")

# -----------------------
# Auto-Refresh / Manual Refresh
# -----------------------
st.markdown("---")
col_button, col_timer = st.columns([1, 4])

# Refresh button
if col_button.button("🔄 Refresh / Re-fetch Data"):
    # Clear the st.cache_data for the fetching function and RERUN
    fetch_and_process_data.clear()
    st.experimental_rerun()

# Auto-refresh timer logic
placeholder = col_timer.empty()
if refresh > 0:
    # Use a placeholder to display the remaining time
    for i in range(refresh, 0, -1):
        with placeholder.container():
            st.markdown(f"Next auto-refresh in **{i}** seconds...")
        time.sleep(1)
    
    # After the loop, clear the cache and rerun the app
    fetch_and_process_data.clear()
    st.experimental_rerun()
else:
    placeholder.markdown("Auto refresh is **disabled**.")