# 📈 DecodeLabs Stock Market Trading & Quantitative Analysis Suite
> **Industrial Training Kit (Batch 2026) | Powered by DecodeLabs**  
> *A 3-Part Quantitative & Fundamental Analysis System Built with Python, Streamlit, Plotly, and `uv`.*

![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-ff4b4b.svg)
![Package Manager](https://img.shields.io/badge/Package%20Manager-uv-purple.svg)
![DecodeLabs](https://img.shields.io/badge/DecodeLabs-Batch%202026-10b981.svg)

---

## 📑 Table of Contents
1. [Overview](#-overview)
2. [Project 1: Technical Analysis & Price Action Engine](#-project-1-technical-analysis--price-action-engine)
3. [Project 2: Fundamental Valuation & Financial Modeling Desk](#-project-2-fundamental-valuation--financial-modeling-desk)
4. [Project 3: Algorithmic Trading Strategy & Backtesting Engine](#-project-3-algorithmic-trading-strategy--backtesting-engine)
5. [Repository Structure](#-repository-structure)
6. [Quick Start Guide (Using `uv`)](#-quick-start-guide-using-uv)
7. [Mathematical Formulas Reference](#-mathematical-formulas-reference)
8. [Author & Credits](#-author--credits)

---

## 📊 Overview

This repository contains the complete quantitative finance portfolio developed during the **DecodeLabs Industrial Training Program**. It shifts market analysis from subjective "guessing" and media hype into cold, deterministic, data-driven probability across three core modules:

* **Project 1:** Candlestick microstructure analysis, trend architectures, momentum validation, and automated risk circuit breakers.
* **Project 2:** SEC EDGAR financial filings extraction, Discounted Cash Flow (DCF) intrinsic modeling, peer valuation matrices, and 30% Margin of Safety gatekeeping.
* **Project 3:** Emotionless trend-following execution engine, asymmetric exit logic (3:1 R:R), 5-year time-series backtesting, and Walk-Forward Optimization (WFO) with purging and embargoing.

---

## 🚀 Project 1: Technical Analysis & Price Action Engine

**Role:** Market Technician  
**Core Goal:** Master visual market architecture, quantify price rejection, and automate trade gatekeeping.

### Key Features
* **Candlestick Microstructure Decomposition:** Quantifies supply overhang (Upper Wick), demand absorption (Lower Wick), and consensus delta (Candle Body).
* **Wick-to-Body Rejection Ratio ($R_{wb}$):** Flags extreme price rejection spikes at structural boundaries.
* **Dynamic Structural Floor & Ceiling:** Automated 50-day rolling Support and Resistance channels.
* **EMA Crossover & RSI Filter:** 50/200 Exponential Moving Average regime detection (Golden Cross / Death Cross) coupled with a **Neutral 50 RSI Threshold Filter**.
* **IPO Decision Router (Gatekeeper):**
  * **Gate A:** Support / Resistance / 50-EMA Boundary Proximity.
  * **Gate B:** 50/200 EMA Regime Alignment.
  * **Gate C:** RSI Momentum $> 50$ (Bullish) or $< 50$ (Bearish).
* **Mechanical Circuit Breakers:**
  * 🚨 **15-Minute Hard Stop:** Tripped when drawdown reaches 50% of daily limit.
  * ⚠️ **Half-Size Rule:** Order sizing cut by 50% after 2 consecutive losses.
  * 🛑 **Session Lockout:** Hard locks platform if 70% of daily limit is reached early.

---

## 🏢 Project 2: Fundamental Valuation & Financial Modeling Desk

**Role:** Financial Analyst  
**Core Goal:** Isolate intrinsic business truth from stock market noise using primary SEC filings (10-K / 10-Q).

### Key Features
* **EDGAR Filings Audit:** Direct financial statement extraction for Revenue, Operating Income (EBIT), Net Income, Diluted EPS, and Free Cash Flow.
* **The D/E Trap Diagnosis:** Identifies how aggressive share buybacks ($100B program) artificially suppress book equity, clarifying that high D/E ratios do not equal credit risk when net cash ($61.88B) is strong.
* **Intrinsic Value DCF Engine:** Discounted Cash Flow engine utilizing WACC ($9.9\%$).
* **Dual Scenario Analysis:**
  * 🟡 **Conservative Baseline:** $6.39\%$ CAGR, $32.0\%$ Margin, $23.2\text{x}$ Exit Multiple $\rightarrow$ **$\$231.04$ Intrinsic Value**.
  * 🟢 **Optimistic Bull Case:** $10.0\%$ CAGR, $33.0\%$ Margin, $30.0\text{x}$ Exit Multiple $\rightarrow$ **$\$360.00$ Intrinsic Value**.
* **Structural Peer Matrix:** Relative valuation comparing **AAPL** against high-margin platform peers (**MSFT**, **GOOGL**).
* **Multiple Contraction Warning:** Analyzes historical P/E re-rating ($12.2\text{x}$ in FY2018 to $37.36\text{x}$ in 2026).
* **The Gatekeeper Rule (Margin of Safety):** Requires a strict $30\%$ discount to intrinsic value before generating an entry price ($\$161.73$), resulting in an institutional **SELL / OVERVALUED** verdict for overextended assets.

---

## 🤖 Project 3: Algorithmic Trading Strategy & Backtesting Engine

**Role:** Quantitative Trader  
**Core Goal:** Build an emotionless execution engine, backtest over 5 years, and prevent overfitting via Walk-Forward Optimization.

### Key Features
* **Look-Ahead Bias Elimination:** Implements strict **Forward-Fill (`ffill`)** data imputation to preserve time-series continuity without future data leakage.
* **Deterministic Conditional Matrix:**
  $$\text{IF } (\text{Fast\_MA} > \text{Slow\_MA}) \text{ AND } (\text{Position} == 0) \rightarrow \text{Execute BUY}$$
  $$\text{ELSE IF } (\text{Unrealized Gain} \ge \text{Target\_TP}) \rightarrow \text{Execute SELL (Profit)}$$
  $$\text{ELSE IF } (\text{Unrealized Loss} \ge \text{Target\_SL}) \rightarrow \text{Execute SELL (Risk Liquidation)}$$
* **Asymmetric Risk Limits:** Hardcodes strict **3:1 Reward-to-Risk ratio** (e.g., $15\%$ TP vs $5\%$ SL).
* **5-Year Historical Simulation:** Generates daily equity curves, trade logs, and underwater drawdown profiles.
* **Core KPI Analytics Suite:** Calculates **Sharpe Ratio**, **Calmar Ratio**, **CAGR %**, **Max Drawdown (MDD)**, **Win Rate %**, and **Profit Factor**.
* **Walk-Forward Optimization (WFO) Engine:**
  * 3-Cycle rolling In-Sample (Train) vs Out-of-Sample (Test) splits.
  * **Purging & Embargoing Quarantine Zones:** Removes overlapping trade durations and post-event correlation leakage between train/test windows.

---

## 📁 Repository Structure

```text
.
├── project_1_technical_analysis/
│   └── Project1.py              # Project 1: Price Action & Circuit Breakers Engine
├── project_2_fundamental_valuation/
│   └── Project2.py              # Project 2: DCF Model & SEC Filings Valuation Desk
├── project_3_quant_backtest/
│   └── Project3.py              # Project 3: Algorithmic Backtester & WFO Engine
├── README.md               # Repository Documentation
