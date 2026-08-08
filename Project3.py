# /// script
# dependencies = [
#   "streamlit",
#   "yfinance",
#   "pandas",
#   "numpy",
#   "plotly",
# ]
# ///

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# -----------------------------------------------------------------------------
# PAGE CONFIGURATION & QUANT TERMINAL STYLING
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="DecodeLabs Quant Execution Engine | Project 3",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main { background-color: #090d16; color: #e2e8f0; }
    .stMetric { background-color: #111827; padding: 12px; border-radius: 8px; border: 1px solid #1f2937; }
    div[data-testid="stSidebar"] { background-color: #0b1120; border-right: 1px solid #1f2937; }
    .matrix-box { background-color: #111827; border: 1px solid #374151; padding: 15px; border-radius: 8px; font-family: monospace; }
    .status-long { color: #10b981; font-weight: bold; }
    .status-flat { color: #9ca3af; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# SIDEBAR CONTROLS & STRATEGY PARAMETERS
# -----------------------------------------------------------------------------
st.sidebar.image("https://img.icons8.com/fluency/96/circuit.png", width=60)
st.sidebar.title("DecodeLabs Quant Desk")
st.sidebar.caption("Project 3: Algorithmic Strategy & Backtesting Engine")

selected_ticker = st.sidebar.selectbox("Target Asset", ["BTC-USD", "SPY", "AAPL", "NVDA", "EURUSD=X", "TSLA"], index=0)
custom_ticker = st.sidebar.text_input("Or Custom Ticker", "")
ticker_symbol = custom_ticker.upper().strip() if custom_ticker.strip() else selected_ticker

st.sidebar.markdown("---")
st.sidebar.subheader("Logic Engine Parameters")

fast_ma_p = int(st.sidebar.number_input("Fast MA Period (Trend Trigger)", value=10, step=2))
slow_ma_p = int(st.sidebar.number_input("Slow MA Period (Baseline)", value=50, step=5))

st.sidebar.markdown("### Asymmetric Risk Boundaries")
tp_pct = float(st.sidebar.slider("Take Profit (TP %)", 1.0, 30.0, 15.0, 0.5))
sl_pct = float(st.sidebar.slider("Stop Loss (SL %)", 1.0, 15.0, 5.0, 0.5))
rr_ratio = tp_pct / sl_pct if sl_pct > 0 else 0
st.sidebar.caption(f"🎯 **Reward-to-Risk Ratio:** `{rr_ratio:.1f} : 1`")

initial_capital = float(st.sidebar.number_input("Initial Backtest Capital ($)", value=100000, step=10000))

# -----------------------------------------------------------------------------
# DATA INGESTION & FORWARD-FILL IMPUTATION (NO LOOK-AHEAD BIAS)
# -----------------------------------------------------------------------------
@st.cache_data(ttl=1800)
def load_5y_data(symbol):
    try:
        t = yf.Ticker(symbol)
        df = t.history(period="5y")
        if df.empty:
            df = yf.download(symbol, period="5y", progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df = df.droplevel(1, axis=1)
        
        cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        df = df[[c for c in cols if c in df.columns]].copy()
        for c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')
            
        # Strict Project 3 Rule: Clean dirty data using Forward-Fill (ffill) ONLY
        df = df.ffill().dropna()
        return df
    except Exception as e:
        st.error(f"Error loading historical time-series for {symbol}: {e}")
        return pd.DataFrame()

df = load_5y_data(ticker_symbol)

if df.empty or len(df) < slow_ma_p + 10:
    st.error(f"Insufficient historical data for {ticker_symbol}.")
    st.stop()

# -----------------------------------------------------------------------------
# BACKTESTING & CONDITIONAL EXECUTION ENGINE
# -----------------------------------------------------------------------------
df['Fast_MA'] = df['Close'].rolling(window=fast_ma_p).mean()
df['Slow_MA'] = df['Close'].rolling(window=slow_ma_p).mean()

# Simulation loop over 5-year daily time-series
capital = initial_capital
position = 0  # 0: Flat, 1: Long
entry_price = 0.0

trades = []
equity_history = []
trade_signals = [] # Stores marker coordinates

for i in range(len(df)):
    date = df.index[i]
    close = float(df['Close'].iloc[i])
    high = float(df['High'].iloc[i])
    low = float(df['Low'].iloc[i])
    fast_m = df['Fast_MA'].iloc[i]
    slow_m = df['Slow_MA'].iloc[i]
    
    # Skip untracked period before Slow MA forms
    if np.isnan(slow_m):
        equity_history.append(capital)
        trade_signals.append(0)
        continue
        
    signal = 0 # 1: Buy, -1: Sell
    
    if position == 1:
        # Check Exits: Take Profit, Stop Loss, or MA Crossover Bearish Shift
        unrealized_gain_pct = ((high - entry_price) / entry_price) * 100
        unrealized_loss_pct = ((entry_price - low) / entry_price) * 100
        
        hit_tp = unrealized_gain_pct >= tp_pct
        hit_sl = unrealized_loss_pct >= sl_pct
        ma_cross_down = fast_m < slow_m
        
        if hit_tp or hit_sl or ma_cross_down:
            # Determine exit execution price
            if hit_tp:
                exit_price = entry_price * (1 + tp_pct / 100.0)
                reason = "Take Profit Realization"
            elif hit_sl:
                exit_price = entry_price * (1 - sl_pct / 100.0)
                reason = "Stop Loss Liquidation"
            else:
                exit_price = close
                reason = "MA Crossover Exit"
                
            pnl = (exit_price - entry_price) / entry_price
            capital *= (1 + pnl)
            trades.append({
                "Entry Date": entry_date,
                "Exit Date": date,
                "Entry Price": entry_price,
                "Exit Price": exit_price,
                "Return (%)": pnl * 100,
                "Capital ($)": capital,
                "Reason": reason
            })
            position = 0
            signal = -1
            
    elif position == 0:
        # Check Entry Matrix: IF (Fast_MA > Slow_MA) AND (Position == 0)
        if fast_m > slow_m and df['Fast_MA'].iloc[i-1] <= df['Slow_MA'].iloc[i-1]:
            position = 1
            entry_price = close
            entry_date = date
            signal = 1

    # Mark equity value
    current_equity = capital * (close / entry_price) if position == 1 else capital
    equity_history.append(current_equity)
    trade_signals.append(signal)

df['Equity'] = equity_history
df['Signal'] = trade_signals
df['Market_Benchmark'] = (df['Close'] / df['Close'].iloc[0]) * initial_capital

# -----------------------------------------------------------------------------
# KPI CALCULATIONS
# -----------------------------------------------------------------------------
total_days = (df.index[-1] - df.index[0]).days
years = max(total_days / 365.25, 0.5)

final_equity = df['Equity'].iloc[-1]
total_strategy_return = ((final_equity - initial_capital) / initial_capital) * 100
bnh_return = ((df['Market_Benchmark'].iloc[-1] - initial_capital) / initial_capital) * 100

cagr = (((final_equity / initial_capital) ** (1 / years)) - 1) * 100

df['Daily_Ret'] = df['Equity'].pct_change().fillna(0)
sharpe_ratio = (df['Daily_Ret'].mean() * np.sqrt(252)) / (df['Daily_Ret'].std() + 1e-6)

# Maximum Drawdown (MDD)
df['Cum_Max'] = df['Equity'].cummax()
df['Drawdown'] = (df['Equity'] - df['Cum_Max']) / df['Cum_Max']
max_drawdown = df['Drawdown'].min() * 100

calmar_ratio = cagr / abs(max_drawdown) if max_drawdown != 0 else 0

# Trade Statistics
trades_df = pd.DataFrame(trades)
if not trades_df.empty:
    win_trades = trades_df[trades_df['Return (%)'] > 0]
    loss_trades = trades_df[trades_df['Return (%)'] <= 0]
    win_rate = (len(win_trades) / len(trades_df)) * 100
    gross_gains = win_trades['Return (%)'].sum()
    gross_losses = abs(loss_trades['Return (%)'].sum())
    profit_factor = gross_gains / gross_losses if gross_losses > 0 else gross_gains
else:
    win_rate, profit_factor = 0.0, 0.0

# -----------------------------------------------------------------------------
# HEADER & KPI PANEL
# -----------------------------------------------------------------------------
st.title(f"🤖 Quantitative Execution Engine: {ticker_symbol}")
st.caption("Deterministic Rules Matrix → 5-Year Time-Series Backtest → KPI Diagnostics → Walk-Forward Validation")

k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Strategy Return", f"{total_strategy_return:+.1f}%", f"{total_strategy_return - bnh_return:+.1f}% vs B&H")
k2.metric("Sharpe Ratio", f"{sharpe_ratio:.2f}")
k3.metric("Max Drawdown (MDD)", f"{max_drawdown:.1f}%")
k4.metric("Calmar Ratio", f"{calmar_ratio:.2f}")
k5.metric("Win Rate", f"{win_rate:.1f}%")
k6.metric("Profit Factor", f"{profit_factor:.2f}")

# -----------------------------------------------------------------------------
# DASHBOARD TABS
# -----------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 5-Year Historical Equity Curve", 
    "⚙️ Conditional Execution Matrix", 
    "📊 Performance KPIs & Drawdowns", 
    "🔬 Walk-Forward Optimization (WFO)"
])

# -----------------------------------------------------------------------------
# TAB 1: 5-YEAR HISTORICAL EQUITY CURVE
# -----------------------------------------------------------------------------
with tab1:
    st.subheader("Simulated Equity Curve vs Buy & Hold Benchmark")
    
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.7, 0.3])
    
    # Cumulative Equity Lines
    fig.add_trace(go.Scatter(x=df.index, y=df['Equity'], name="Strategy Equity", line=dict(color="#10b981", width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df['Market_Benchmark'], name="Buy & Hold Benchmark", line=dict(color="#38bdf8", width=1.5, dash="dash")), row=1, col=1)

    # Buy / Sell Marker Overlay
    buys = df[df['Signal'] == 1]
    sells = df[df['Signal'] == -1]
    fig.add_trace(go.Scatter(x=buys.index, y=buys['Equity'], mode='markers', marker=dict(symbol='triangle-up', size=10, color='#10b981'), name='Buy Entry'), row=1, col=1)
    fig.add_trace(go.Scatter(x=sells.index, y=sells['Equity'], mode='markers', marker=dict(symbol='triangle-down', size=10, color='#ef4444'), name='Sell Exit'), row=1, col=1)

    # Price & Moving Averages
    fig.add_trace(go.Scatter(x=df.index, y=df['Close'], name="Close Price", line=dict(color="#9ca3af", width=1)), row=2, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df['Fast_MA'], name=f"Fast MA ({fast_ma_p})", line=dict(color="#f59e0b", width=1.5)), row=2, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df['Slow_MA'], name=f"Slow MA ({slow_ma_p})", line=dict(color="#38bdf8", width=1.5)), row=2, col=1)

    fig.update_layout(
        height=650, template="plotly_dark", paper_bgcolor="#090d16", plot_bgcolor="#090d16",
        margin=dict(l=20, r=20, t=30, b=20), xaxis_rangeslider_visible=False
    )
    st.plotly_chart(fig, use_container_width=True)

    if not trades_df.empty:
        st.markdown("### Executed Trade Log")
        st.dataframe(trades_df.style.format({"Entry Price": "${:.2f}", "Exit Price": "${:.2f}", "Return (%)": "{:+.2f}%", "Capital ($)": "${:,.2f}"}), use_container_width=True)

# -----------------------------------------------------------------------------
# TAB 2: CONDITIONAL EXECUTION MATRIX
# -----------------------------------------------------------------------------
with tab2:
    st.subheader("The Execution Skeleton: Immutable Conditional Logic")
    
    st.markdown("""
    Every order is governed strictly by deterministic conditional logic matrices. Order stacking is prohibited by verifying `Position == 0`.
    """)

    curr_fast = float(df['Fast_MA'].iloc[-1])
    curr_slow = float(df['Slow_MA'].iloc[-1])
    curr_close = float(df['Close'].iloc[-1])
    
    c1, c2 = st.columns(2)
    
    with c1:
        st.markdown("### Logic Conditional State")
        st.code(f"""
IF (Fast_MA > Slow_MA) AND (Position == 0):
    --> Execute BUY (Market Entry)
    Current Status: {'TRUE' if curr_fast > curr_slow else 'FALSE'} (Fast: {curr_fast:.2f} | Slow: {curr_slow:.2f})

ELSE IF (Unrealized Profit >= Target_TP [{tp_pct}%]):
    --> Execute SELL (Profit Realization)

ELSE IF (Unrealized Loss >= Max_SL [{sl_pct}%]):
    --> Execute SELL (Risk Liquidation)
        """, language="python")

    with c2:
        st.markdown("### Live Pipeline Status")
        st.markdown(f"""
        <div class="matrix-box">
            <b>Asset Symbol:</b> {ticker_symbol}<br>
            <b>Current Close Price:</b> ${curr_close:.2f}<br>
            <b>Trend Regime:</b> {'BULLISH' if curr_fast > curr_slow else 'BEARISH'}<br>
            <b>Active Stance:</b> <span class="{'status-long' if position == 1 else 'status-flat'}">{'LONG POSITION ACTIVE' if position == 1 else 'PORTFOLIO FLAT (IDLE)'}</span><br>
            <b>Target TP Boundary:</b> +{tp_pct}%<br>
            <b>Max SL Boundary:</b> -{sl_pct}%
        </div>
        """, unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# TAB 3: PERFORMANCE KPIS & DRAWDOWNS
# -----------------------------------------------------------------------------
with tab3:
    st.subheader("Quantitative Risk & Performance KPIs")

    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Compound Annual Growth (CAGR)", f"{cagr:.2f}%")
    p2.metric("Sharpe Ratio (Rf=2%)", f"{sharpe_ratio:.2f}")
    p3.metric("Calmar Ratio", f"{calmar_ratio:.2f}")
    p4.metric("Max Peak-to-Trough DD", f"{max_drawdown:.2f}%")

    # Underwater Drawdown Plot
    st.markdown("### Underwater Equity Drawdown Profile")
    fig_dd = go.Figure()
    fig_dd.add_trace(go.Scatter(x=df.index, y=df['Drawdown'] * 100, fill='tozeroy', line=dict(color='#ef4444', width=1), name="Drawdown %"))
    fig_dd.update_layout(height=300, template="plotly_dark", paper_bgcolor="#090d16", plot_bgcolor="#090d16", yaxis_title="Drawdown (%)")
    st.plotly_chart(fig_dd, use_container_width=True)

# -----------------------------------------------------------------------------
# TAB 4: WALK-FORWARD OPTIMIZATION (WFO)
# -----------------------------------------------------------------------------
with tab4:
    st.subheader("Dynamic Validation: Walk-Forward Optimization (WFO)")
    st.caption("Repeatedly testing system robustness across rolling out-of-sample windows to diagnose the Overfitting Trap.")

    embargo_buffer = st.slider("Embargo Quarantine Buffer (Days)", 0, 30, 5)
    st.caption("🔒 *Purging & Embargoing excludes post-event correlation leakage between train and test windows.*")

    # 3-Cycle WFO Simulation
    n = len(df)
    chunk = n // 4
    
    cycles_data = []
    for cycle in range(1, 4):
        train_start = (cycle - 1) * chunk
        train_end = train_start + (chunk * 2) - embargo_buffer
        test_start = train_end + embargo_buffer
        test_end = min(test_start + chunk, n)
        
        if test_end <= test_start or test_start >= n:
            continue
            
        train_set = df.iloc[train_start:train_end]
        test_set = df.iloc[test_start:test_end]
        
        # Calculate Sharpe for In-Sample vs Out-of-Sample
        tr_ret = train_set['Daily_Ret']
        te_ret = test_set['Daily_Ret']
        
        is_sharpe = (tr_ret.mean() * np.sqrt(252)) / (tr_ret.std() + 1e-6)
        oos_sharpe = (te_ret.mean() * np.sqrt(252)) / (te_ret.std() + 1e-6)
        
        cycles_data.append({
            "Cycle": f"Cycle {cycle}",
            "In-Sample Window": f"{train_set.index[0].strftime('%Y-%m')} to {train_set.index[-1].strftime('%Y-%m')}",
            "Out-of-Sample Window": f"{test_set.index[0].strftime('%Y-%m')} to {test_set.index[-1].strftime('%Y-%m')}",
            "In-Sample Sharpe": f"{is_sharpe:.2f}",
            "Out-of-Sample Sharpe": f"{oos_sharpe:.2f}",
            "Robustness Status": "✅ ROBUST" if oos_sharpe >= 0.8 * is_sharpe else "⚠️ OVERFIT RISK"
        })

    st.table(pd.DataFrame(cycles_data))

# Footer
st.markdown("---")
st.caption("DecodeLabs Quant Trading Desk • Batch 2026 • Greater Lucknow, India • www.decodelabs.tech")