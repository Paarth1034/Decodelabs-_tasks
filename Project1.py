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
# PAGE CONFIGURATION & STYLING
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="DecodeLabs Trading Engine | Project 1",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main { background-color: #0b1325; color: #e2e8f0; }
    .stMetric { background-color: #152238; padding: 12px; border-radius: 8px; border: 1px solid #1e293b; }
    div[data-testid="stSidebar"] { background-color: #0f172a; border-right: 1px solid #1e293b; }
    .gate-card { padding: 15px; border-radius: 8px; margin-bottom: 10px; font-weight: bold; }
    .gate-pass { background-color: #064e3b; border: 1px solid #059669; color: #34d399; }
    .gate-fail { background-color: #7f1d1d; border: 1px solid #dc2626; color: #fca5a5; }
    .execute-box { background-color: #022c22; border: 2px solid #10b981; padding: 20px; border-radius: 10px; text-align: center; }
    .idle-box { background-color: #451a03; border: 2px solid #f59e0b; padding: 20px; border-radius: 10px; text-align: center; }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# SIDEBAR CONTROLS
# -----------------------------------------------------------------------------
st.sidebar.title("DecodeLabs Desk")
st.sidebar.caption("Project 1: Technical Analysis & Price Action")

asset_choice = st.sidebar.selectbox("Select Symbol", ["BTC-USD", "SPY", "EURUSD=X", "AAPL", "NVDA", "TSLA", "MSFT"], index=0)
custom_ticker = st.sidebar.text_input("Or Custom Ticker (e.g. AMZN)", "")
ticker = custom_ticker.upper().strip() if custom_ticker.strip() else asset_choice

timeframe = st.sidebar.selectbox("Data Range", ["6m", "1y", "2y", "5y"], index=1)

st.sidebar.markdown("---")
st.sidebar.subheader("Engine Parameters")
ema_fast_p = int(st.sidebar.number_input("Fast EMA Period", value=50, step=5))
ema_slow_p = int(st.sidebar.number_input("Slow EMA Period", value=200, step=5))
rsi_period = int(st.sidebar.number_input("RSI Period", value=14, step=1))
rsi_neutral = float(st.sidebar.slider("RSI Neutral Threshold", 40, 60, 50))
r_wb_threshold = float(st.sidebar.slider("High Rejection R_wb Threshold", 1.0, 5.0, 2.0, 0.1))

# -----------------------------------------------------------------------------
# DATA LOADER (BULLETPROOF SINGLE-LEVEL DATAFRAME)
# -----------------------------------------------------------------------------
@st.cache_data(ttl=1800)
def fetch_data(symbol, period):
    try:
        t = yf.Ticker(symbol)
        df = t.history(period=period)
        if df.empty:
            df = yf.download(symbol, period=period, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df = df.droplevel(1, axis=1)
        
        cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        df = df[[c for c in cols if c in df.columns]].copy()
        for c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')
        df = df.dropna()
        return df
    except Exception as e:
        st.error(f"Error fetching data for {symbol}: {e}")
        return pd.DataFrame()

df = fetch_data(ticker, timeframe)

if df.empty or len(df) < 10:
    st.error(f"Could not load market data for ticker '{ticker}'. Check symbol or internet connection.")
    st.stop()

# -----------------------------------------------------------------------------
# INDICATORS & FORMULAS
# -----------------------------------------------------------------------------
upper_wick = df['High'] - np.maximum(df['Open'], df['Close'])
lower_wick = np.minimum(df['Open'], df['Close']) - df['Low']
candle_body = (df['Open'] - df['Close']).abs()
total_wick = upper_wick + lower_wick

df['Upper_Wick'] = upper_wick
df['Lower_Wick'] = lower_wick
df['Candle_Body'] = candle_body
df['Total_Wick'] = total_wick

# Formula: R_wb = [(High - max(O,C)) + (min(O,C) - Low)] / |Open - Close|
df['R_wb'] = total_wick / np.where(candle_body == 0, 1e-6, candle_body)
df['wb'] = df['R_wb']

# Exponential Moving Averages
df['EMA_Fast'] = df['Close'].ewm(span=ema_fast_p, adjust=False).mean()
df['EMA_Slow'] = df['Close'].ewm(span=ema_slow_p, adjust=False).mean()

# RSI
delta = df['Close'].diff()
gain = delta.clip(lower=0).rolling(window=rsi_period).mean()
loss = (-delta.clip(upper=0)).rolling(window=rsi_period).mean()
rs = gain / np.where(loss == 0, 1e-6, loss)
df['RSI'] = 100 - (100 / (1 + rs))

# ATR Volatility
high_low = df['High'] - df['Low']
high_close = (df['High'] - df['Close'].shift()).abs()
low_close = (df['Low'] - df['Close'].shift()).abs()
true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
df['ATR'] = true_range.rolling(14).mean()

# Dynamic Support / Resistance Boundaries
df['Support_50'] = df['Low'].rolling(window=50).min()
df['Resistance_50'] = df['High'].rolling(window=50).max()

# Volume Averages
df['Vol_1M'] = df['Volume'].rolling(20).mean()

# Safe Scalar Extractions for Display Metrics
close_val = float(df['Close'].iloc[-1])
prev_close = float(df['Close'].iloc[-2]) if len(df) > 1 else close_val
pct_change = ((close_val - prev_close) / prev_close) * 100 if prev_close != 0 else 0.0

ema_fast_val = float(df['EMA_Fast'].iloc[-1])
ema_slow_val = float(df['EMA_Slow'].iloc[-1])
rsi_val = float(df['RSI'].iloc[-1]) if not np.isnan(df['RSI'].iloc[-1]) else 50.0
r_wb_val = float(df['R_wb'].iloc[-1]) if not np.isnan(df['R_wb'].iloc[-1]) else 0.0
wb = r_wb_val
atr_val = float(df['ATR'].iloc[-1]) if not np.isnan(df['ATR'].iloc[-1]) else close_val * 0.02
supp_val = float(df['Support_50'].iloc[-1]) if not np.isnan(df['Support_50'].iloc[-1]) else close_val * 0.9
res_val = float(df['Resistance_50'].iloc[-1]) if not np.isnan(df['Resistance_50'].iloc[-1]) else close_val * 1.1

# -----------------------------------------------------------------------------
# HEADER & KPI PANEL
# -----------------------------------------------------------------------------
st.title(f"⚡ Market Technician Engine: {ticker}")
st.caption("Systematic Processing: OHLC Microstructure → EMA Regime → RSI Momentum → Execution Switches")

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Close Price", f"${close_val:.2f}", f"{pct_change:+.2f}%")
k2.metric(f"{ema_fast_p}-EMA", f"${ema_fast_val:.2f}")
k3.metric(f"{ema_slow_p}-EMA", f"${ema_slow_val:.2f}")
k4.metric("RSI (14)", f"{rsi_val:.1f}", f"{rsi_val - rsi_neutral:+.1f} vs Neutral")
k5.metric("Rejection Ratio (R_wb)", f"{r_wb_val:.2f}", "High Rejection" if r_wb_val > r_wb_threshold else "Normal")

# -----------------------------------------------------------------------------
# TABS
# -----------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Interactive Chart Architecture", 
    "🔬 Candlestick Microstructure", 
    "⚙️ IPO Decision Engine", 
    "🛡️ Risk Circuit Breakers"
])

# TAB 1: CHART ARCHITECTURE
with tab1:
    st.subheader("Multi-Layer Architectural Chart")
    
    fig = make_subplots(
        rows=3, cols=1, 
        shared_xaxes=True, 
        vertical_spacing=0.03,
        row_heights=[0.6, 0.2, 0.2],
        subplot_titles=("Price Action & Boundaries", "Volume Energy", "RSI Momentum Filter")
    )

    fig.add_trace(go.Candlestick(
        x=df.index, open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'],
        name="OHLC"
    ), row=1, col=1)

    fig.add_trace(go.Scatter(x=df.index, y=df['EMA_Fast'], mode='lines', line=dict(color='#38bdf8', width=1.5), name=f'{ema_fast_p}-EMA'), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df['EMA_Slow'], mode='lines', line=dict(color='#f59e0b', width=2), name=f'{ema_slow_p}-EMA'), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df['Resistance_50'], mode='lines', line=dict(color='#ef4444', width=1, dash='dash'), name='Resistance Ceiling'), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df['Support_50'], mode='lines', line=dict(color='#10b981', width=1, dash='dash'), name='Support Floor'), row=1, col=1)

    rejections = df[df['R_wb'] > r_wb_threshold]
    if not rejections.empty:
        fig.add_trace(go.Scatter(
            x=rejections.index, y=rejections['High'] * 1.01,
            mode='markers', marker=dict(symbol='triangle-down', size=8, color='#ec4899'),
            name=f'High R_wb (>{r_wb_threshold})'
        ), row=1, col=1)

    colors = ['#10b981' if c >= o else '#ef4444' for c, o in zip(df['Close'], df['Open'])]
    fig.add_trace(go.Bar(x=df.index, y=df['Volume'], marker_color=colors, name='Volume'), row=2, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df['Vol_1M'], line=dict(color='#facc15', width=1.5), name='1M Vol Avg'), row=2, col=1)

    fig.add_trace(go.Scatter(x=df.index, y=df['RSI'], line=dict(color='#a855f7', width=1.5), name='RSI'), row=3, col=1)
    fig.add_hline(y=rsi_neutral, line_dash="dash", line_color="white", row=3, col=1)
    fig.add_hline(y=70, line_dash="dot", line_color="#ef4444", row=3, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="#10b981", row=3, col=1)

    fig.update_layout(
        height=700,
        template="plotly_dark",
        paper_bgcolor="#0b1325",
        plot_bgcolor="#0b1325",
        margin=dict(l=20, r=20, t=40, b=20),
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )

    st.plotly_chart(fig, use_container_width=True)

# TAB 2: CANDLESTICK MICROSTRUCTURE
with tab2:
    st.subheader("Compressed Data Packet Decomposition")
    
    col_a, col_b = st.columns([1, 1])
    latest_row = df.iloc[-1]
    
    with col_a:
        st.markdown("### Latest Candlestick Structure")
        mc_df = pd.DataFrame({
            "Component": ["Upper Wick", "Candle Body", "Lower Wick", "Volume Column"],
            "Value": [
                f"${float(latest_row['Upper_Wick']):.2f}", 
                f"${float(latest_row['Candle_Body']):.2f}", 
                f"${float(latest_row['Lower_Wick']):.2f}", 
                f"{float(latest_row['Volume']):,.0f}"
            ],
            "Microstructure Meaning": [
                "Sellers overrode buyers; localized supply overhang.",
                "Sustained market consensus price delta.",
                "Buyers overrode sellers; localized demand absorption.",
                "Total energy expended; validates structural integrity."
            ]
        })
        st.table(mc_df)

    with col_b:
        st.markdown("### Wick-to-Body Price Rejection ($R_{wb}$)")
        st.latex(r"R_{wb} = \frac{(High - \max(Open, Close)) + (\min(Open, Close) - Low)}{|Open - Close|}")
        
        st.info(f"**Current $R_{wb}$ Ratio:** `{r_wb_val:.2f}`")
        if r_wb_val > r_wb_threshold:
            st.warning("⚠️ **Extreme Price Rejection Detected:** Strong liquidity absorption occurring at this zone.")
        else:
            st.success("✅ **Normal Candle Body Ratio:** Price action represents steady flow without rejection spikes.")

    st.markdown("---")
    st.markdown("### Top Historical Rejection Zones ($R_{wb} > 3.0$)")
    high_rwb = df[df['R_wb'] > 3.0][['Open', 'High', 'Low', 'Close', 'R_wb', 'Volume']].sort_index(ascending=False).head(10)
    st.dataframe(high_rwb.style.format({"Open": "${:.2f}", "High": "${:.2f}", "Low": "${:.2f}", "Close": "${:.2f}", "R_wb": "{:.2f}", "Volume": "{:,.0f}"}))

# TAB 3: IPO DECISION ENGINE
with tab3:
    st.subheader("The IPO Decision Router")

    near_supp = abs(close_val - supp_val) / close_val < 0.02
    near_res = abs(close_val - res_val) / close_val < 0.02
    near_ema = abs(close_val - ema_fast_val) / close_val < 0.02
    gate_a_passed = near_supp or near_res or near_ema

    bullish_ema = ema_fast_val > ema_slow_val
    bearish_ema = ema_fast_val < ema_slow_val
    gate_b_passed = bullish_ema or bearish_ema

    gate_c_long = rsi_val > rsi_neutral
    gate_c_short = rsi_val < rsi_neutral

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("#### Gate A: Boundary Filter")
        if gate_a_passed:
            st.markdown('<div class="gate-card gate-pass">✅ GATE A CLEARED<br><small>Near structural boundary.</small></div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="gate-card gate-fail">❌ GATE A FAILED<br><small>In middle of range.</small></div>', unsafe_allow_html=True)

    with col2:
        st.markdown("#### Gate B: EMA Alignment")
        if gate_b_passed:
            regime = "Bullish (50 > 200)" if bullish_ema else "Bearish (50 < 200)"
            st.markdown(f'<div class="gate-card gate-pass">✅ GATE B CLEARED<br><small>{regime}</small></div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="gate-card gate-fail">❌ GATE B FAILED<br><small>Structure undefined.</small></div>', unsafe_allow_html=True)

    with col3:
        st.markdown("#### Gate C: RSI Momentum")
        if gate_c_long:
            st.markdown(f'<div class="gate-card gate-pass">✅ GATE C CLEARED (LONG)<br><small>RSI ({rsi_val:.1f}) > {rsi_neutral}</small></div>', unsafe_allow_html=True)
        elif gate_c_short:
            st.markdown(f'<div class="gate-card gate-pass">✅ GATE C CLEARED (SHORT)<br><small>RSI ({rsi_val:.1f}) < {rsi_neutral}</small></div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="gate-card gate-fail">❌ GATE C FAILED<br><small>RSI neutral.</small></div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### Execution Decision Switch")

    if gate_a_passed and bullish_ema and gate_c_long:
        sl_p = close_val - (1.5 * atr_val)
        tp_p = close_val + (2.5 * atr_val)
        st.markdown(f"""
        <div class="execute-box">
            <h2 style="color:#10b981; margin:0;">🚀 BINARY SWITCH: EXECUTE LONG</h2>
            <hr style="border-color:#10b981;">
            <div style="display:flex; justify-content:space-around; font-size:1.1em;">
                <div><b>Entry Target:</b> ${close_val:.2f}</div>
                <div><b>Stop-Loss:</b> <span style="color:#f87171;">${sl_p:.2f}</span></div>
                <div><b>Take-Profit:</b> <span style="color:#34d399;">${tp_p:.2f}</span></div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    elif gate_a_passed and bearish_ema and gate_c_short:
        sl_p = close_val + (1.5 * atr_val)
        tp_p = close_val - (2.5 * atr_val)
        st.markdown(f"""
        <div class="execute-box" style="border-color:#ef4444; background-color:#3f0f13;">
            <h2 style="color:#ef4444; margin:0;">🔻 BINARY SWITCH: EXECUTE SHORT</h2>
            <hr style="border-color:#ef4444;">
            <div style="display:flex; justify-content:space-around; font-size:1.1em;">
                <div><b>Entry Target:</b> ${close_val:.2f}</div>
                <div><b>Stop-Loss:</b> <span style="color:#f87171;">${sl_p:.2f}</span></div>
                <div><b>Take-Profit:</b> <span style="color:#34d399;">${tp_p:.2f}</span></div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="idle-box">
            <h2 style="color:#f59e0b; margin:0;">⏸️ BINARY SWITCH: IDLE (STANDBY)</h2>
            <p style="color:#e2e8f0; margin-top:5px;">Gate criteria unfulfilled. Standby until full alignment.</p>
        </div>
        """, unsafe_allow_html=True)

# TAB 4: RISK CIRCUIT BREAKERS
with tab4:
    st.subheader("Mechanical Circuit Breakers")

    st.sidebar.markdown("---")
    st.sidebar.subheader("Risk Control")
    account_size = float(st.sidebar.number_input("Account Capital ($)", value=100000, step=5000))
    daily_limit = float(st.sidebar.number_input("Daily Loss Limit ($)", value=2000, step=250))
    
    c1, c2 = st.columns(2)
    with c1:
        current_drawdown = float(st.number_input("Current Drawdown ($)", value=1100, step=100))
    with c2:
        consecutive_losses = int(st.number_input("Consecutive Losses", value=2, step=1))

    dd_pct = (current_drawdown / daily_limit) * 100 if daily_limit > 0 else 0

    cb1, cb2, cb3 = st.columns(3)

    with cb1:
        st.markdown("#### Protocol 1: 15-Min Hard Stop")
        if dd_pct >= 50:
            st.error(f"🚨 **BREAKER TRIPPED** ({dd_pct:.0f}% of limit)")
            st.caption("Step away from the desk for 15 minutes.")
        else:
            st.success(f"🟢 **INACTIVE** ({dd_pct:.0f}% / 50%)")

    with cb2:
        st.markdown("#### Protocol 2: Half-Size Rule")
        if consecutive_losses >= 2:
            st.warning(f"⚠️ **BREAKER TRIPPED** ({consecutive_losses} losses)")
            st.caption("Subsequent position size reduced by 50%.")
        else:
            st.success("🟢 **INACTIVE** (100% sizing)")

    with cb3:
        st.markdown("#### Protocol 3: Session Lockout")
        if dd_pct >= 70:
            st.error(f"🛑 **HARD LOCKOUT** ({dd_pct:.0f}% of limit)")
            st.caption("Hard lock on platform.")
        else:
            st.success(f"🟢 **INACTIVE** ({dd_pct:.0f}% / 70%)")

    st.markdown("---")
    st.markdown("### Position Sizing Engine")
    
    risk_pct = float(st.slider("Max Risk Per Trade (%)", 0.5, 3.0, 1.0, 0.25))
    risk_dlr = account_size * (risk_pct / 100.0)
    
    if consecutive_losses >= 2:
        risk_dlr *= 0.5

    atr_risk = 1.5 * atr_val
    pos_units = risk_dlr / atr_risk if atr_risk > 0 else 0

    p1, p2, p3 = st.columns(3)
    p1.metric("Max Risk ($)", f"${risk_dlr:,.2f}")
    p2.metric("ATR Stop Distance", f"${atr_risk:.2f}")
    p3.metric("Max Units", f"{int(pos_units)} shares")

st.markdown("---")
st.caption("DecodeLabs Stock Market Trading & Analysis Desk • Batch 2026")