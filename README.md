# Options ML Strategy Predictor

<p align="center">
  <img src="docs/images/logo.png" alt="Options ML Logo" width="200"/>
</p>

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

> **ML-powered options strategy prediction system inspired by Sheldon Natenberg's "Option Volatility and Pricing"**

This project implements a comprehensive machine learning pipeline for predicting optimal options trading strategies based on market conditions, volatility regimes, and price action patterns.

---

## 📚 Table of Contents

- [Features](#-features)
- [Strategies Covered](#-strategies-covered)
- [Strategy Visualizations](#-strategy-visualizations)
- [Project Architecture](#-project-architecture)
- [Installation](#-installation)
- [Quick Start](#-quick-start)
- [Data Sources](#-data-sources)
- [Feature Engineering](#-feature-engineering)
- [Model Architecture](#-model-architecture)
- [Backtesting](#-backtesting)
- [Deployment](#-deployment)
- [Contributing](#-contributing)
- [References](#-references)

---

## ✨ Features

- **Comprehensive Strategy Coverage**: All 25+ strategies from Natenberg's book
- **Multi-Model Ensemble**: Specialized models for directional, volatility, and time strategies
- **Real-Time Inference**: Sub-second strategy recommendations
- **Interactive Visualizations**: Animated P&L diagrams for each strategy
- **Robust Backtesting**: Realistic simulation with transaction costs and Greeks monitoring
- **Production-Ready**: Docker deployment with monitoring and alerting

---

## 📊 Strategies Covered

### Basic Strategies
| Strategy | Type | Directional Bias |
|----------|------|------------------|
| Long Call | Bullish | Strong Bullish |
| Short Call | Bearish | Bearish/Neutral |
| Long Put | Bearish | Strong Bearish |
| Short Put | Bullish | Bullish/Neutral |
| Covered Call | Income | Neutral/Mildly Bullish |
| Protective Put | Hedge | Bullish with Protection |

### Vertical Spreads
| Strategy | Max Profit | Max Loss | Breakeven |
|----------|------------|----------|-----------|
| Bull Call Spread | Strike Width - Net Debit | Net Debit | Lower Strike + Debit |
| Bear Call Spread | Net Credit | Strike Width - Credit | Lower Strike + Credit |
| Bull Put Spread | Net Credit | Strike Width - Credit | Higher Strike - Credit |
| Bear Put Spread | Strike Width - Net Debit | Net Debit | Higher Strike - Debit |

### Volatility Strategies
- **Long Straddle/Strangle**: Profit from large moves in either direction
- **Short Straddle/Strangle**: Profit from low volatility and time decay
- **Ratio Spreads**: Asymmetric volatility plays
- **Backspreads**: Unlimited profit potential with limited risk

### Complex Strategies
- **Butterfly Spreads**: Profit from price staying near a target
- **Condor Spreads**: Wider profit zone than butterflies
- **Iron Butterfly/Condor**: Credit spreads with defined risk
- **Calendar Spreads**: Profit from time decay differential
- **Diagonal Spreads**: Combine directional and time decay plays

### Synthetic Positions
- **Synthetic Long/Short Stock**: Replicate stock exposure with options
- **Conversions/Reversals**: Arbitrage positions
- **Box Spreads**: Risk-free rate arbitrage

---

## 🎨 Strategy Visualizations

Our visualization module generates interactive payoff diagrams and animations for all strategies. Run `python scripts/generate_visualizations.py` to generate all images.

### Basic Options Payoffs
<p align="center">
  <img src="images/basic_options_payoffs.png" alt="Basic Options Payoffs" width="800"/>
</p>

*Long and short positions for calls and puts, showing profit/loss at expiration.*

### Vertical Spreads
<p align="center">
  <img src="images/vertical_spreads.png" alt="Vertical Spreads" width="800"/>
</p>

*Bull/Bear call and put spreads with defined risk and reward profiles.*

### Straddles & Strangles
<p align="center">
  <img src="images/straddle_strangle.png" alt="Straddles and Strangles" width="800"/>
</p>

*Volatility strategies that profit from large price moves in either direction (long) or from price stability (short).*

### Butterfly Spreads
<p align="center">
  <img src="images/butterfly_spreads.png" alt="Butterfly Spreads" width="800"/>
</p>

*Neutral strategies that profit when price stays near a target strike at expiration.*

### Iron Condor
<p align="center">
  <img src="images/iron_condor.png" alt="Iron Condor" width="700"/>
</p>

*Popular income strategy with defined risk, profits from low volatility and time decay.*

### Calendar Spreads
<p align="center">
  <img src="images/calendar_spread.png" alt="Calendar Spread" width="700"/>
</p>

*Time spread showing how the position value changes as the front month approaches expiration.*

### Ratio Spreads
<p align="center">
  <img src="images/ratio_spreads.png" alt="Ratio Spreads" width="800"/>
</p>

*Asymmetric volatility plays with different quantities of long and short options.*

### The Greeks
<p align="center">
  <img src="images/greeks_profiles.png" alt="Greeks Profiles" width="800"/>
</p>

*Delta, Gamma, Theta, and Vega profiles showing how option sensitivities change with price.*

### Strategy Summary
<p align="center">
  <img src="images/all_strategies_summary.png" alt="All Strategies Summary" width="900"/>
</p>

*Quick reference showing payoff profiles for 12 common options strategies.*

### Animated Visualizations

#### Time Decay Animation
<p align="center">
  <img src="images/time_decay_animation.gif" alt="Time Decay Animation" width="600"/>
</p>

*Watch how option value erodes as expiration approaches - the time value (blue shaded area) shrinks to zero.*

#### Volatility Impact Animation
<p align="center">
  <img src="images/volatility_impact_animation.gif" alt="Volatility Impact Animation" width="600"/>
</p>

*See how implied volatility affects option prices - higher IV expands both call and put values.*

---

## 🏗 Project Architecture

```
options_ml_project/
├── 📁 data/
│   ├── raw/                    # Raw market data
│   ├── processed/              # Cleaned and validated data
│   └── features/               # Computed features
├── 📁 src/
│   ├── data_collection/        # Data ingestion pipelines
│   │   ├── options_chain.py    # Options chain collector
│   │   ├── spot_prices.py      # Underlying price data
│   │   ├── iv_surface.py       # Implied volatility surfaces
│   │   └── macro_data.py       # VIX, rates, sector data
│   ├── feature_engineering/    # Feature computation
│   │   ├── volatility.py       # Vol features (HV, IV rank, skew)
│   │   ├── price_action.py     # Technical indicators
│   │   ├── options_flow.py     # Put/call ratios, GEX
│   │   └── regime.py           # Market regime detection
│   ├── models/                 # ML models
│   │   ├── directional/        # Calls, puts, verticals
│   │   ├── volatility/         # Straddles, strangles
│   │   ├── time_spreads/       # Calendars, diagonals
│   │   ├── complex/            # Butterflies, condors
│   │   └── ensemble/           # Meta-models
│   ├── backtesting/            # Backtesting framework
│   │   ├── simulator.py        # Trade simulation engine
│   │   ├── risk_manager.py     # Greeks-based risk mgmt
│   │   └── metrics.py          # Performance analytics
│   ├── deployment/             # Production serving
│   │   ├── inference.py        # Real-time predictions
│   │   └── monitoring.py       # Model monitoring
│   └── visualization/          # Strategy visualizations
│       ├── payoff_diagrams.py  # P&L charts
│       └── animations.py       # Animated visualizations
├── 📁 notebooks/
│   ├── eda/                    # Exploratory analysis
│   └── experiments/            # Model experiments
├── 📁 configs/                 # Configuration files
├── 📁 tests/                   # Unit tests
└── 📁 mlflow_artifacts/        # Model artifacts
```

---

## 🚀 Installation

### Prerequisites
- Python 3.9+
- PostgreSQL with TimescaleDB (for time-series data)
- Redis (for caching)
- Docker (for deployment)

### Step 1: Clone the Repository
```bash
git clone https://github.com/yourusername/options-ml-project.git
cd options-ml-project
```

### Step 2: Create Virtual Environment
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Configure Data Sources
```bash
cp configs/data_sources.example.yaml configs/data_sources.yaml
# Edit configs/data_sources.yaml with your API keys
```

### Step 5: Initialize Database
```bash
python scripts/init_database.py
```

---

## ⚡ Quick Start

### 1. Collect Historical Data
```python
from src.data_collection import OptionsChainCollector

collector = OptionsChainCollector(symbol="SPY")
collector.fetch_historical(start_date="2020-01-01", end_date="2024-01-01")
```

### 2. Generate Features
```python
from src.feature_engineering import FeaturePipeline

pipeline = FeaturePipeline(symbol="SPY")
features = pipeline.compute_all_features()
```

### 3. Train Models
```python
from src.models.ensemble import StrategyEnsemble

ensemble = StrategyEnsemble()
ensemble.fit(features, targets)
```

### 4. Get Strategy Recommendations
```python
from src.deployment import StrategyPredictor

predictor = StrategyPredictor.load("models/ensemble_v1.pkl")
recommendations = predictor.predict(current_market_data)

print(recommendations)
# Output:
# [
#   {"strategy": "Iron Condor", "confidence": 0.82, "expected_return": 3.2%},
#   {"strategy": "Bull Put Spread", "confidence": 0.76, "expected_return": 2.8%},
#   {"strategy": "Short Strangle", "confidence": 0.71, "expected_return": 4.1%}
# ]
```

### 5. Visualize Strategies
```python
from src.visualization import StrategyAnimator

animator = StrategyAnimator()
animator.create_animation("iron_condor", save_path="animations/iron_condor.gif")
```

---

## 📈 Data Sources

### Supported Data Providers

| Provider | Data Type | Free Tier | Notes |
|----------|-----------|-----------|-------|
| Polygon.io | Options chains, OHLCV | Limited | Best for real-time |
| Tradier | Options chains | Yes | Good free tier |
| CBOE | VIX, IV indices | Public | Official source |
| Yahoo Finance | OHLCV, basic options | Yes | Rate limited |
| Alpha Vantage | OHLCV, fundamentals | Yes | 5 calls/min free |

### Data Schema

```sql
-- Options chains table
CREATE TABLE options_chains (
    timestamp TIMESTAMPTZ NOT NULL,
    symbol VARCHAR(10) NOT NULL,
    expiration DATE NOT NULL,
    strike DECIMAL(10, 2) NOT NULL,
    option_type CHAR(1) NOT NULL,  -- 'C' or 'P'
    bid DECIMAL(10, 4),
    ask DECIMAL(10, 4),
    last DECIMAL(10, 4),
    volume INTEGER,
    open_interest INTEGER,
    implied_volatility DECIMAL(8, 6),
    delta DECIMAL(8, 6),
    gamma DECIMAL(8, 6),
    theta DECIMAL(8, 6),
    vega DECIMAL(8, 6),
    PRIMARY KEY (timestamp, symbol, expiration, strike, option_type)
);
```

---

## 🔧 Feature Engineering

### Volatility Features
```python
# Historical Volatility (multiple windows)
hv_5 = returns.rolling(5).std() * np.sqrt(252)
hv_21 = returns.rolling(21).std() * np.sqrt(252)
hv_63 = returns.rolling(63).std() * np.sqrt(252)

# IV Rank and Percentile
iv_rank = (current_iv - iv_52w_low) / (iv_52w_high - iv_52w_low)
iv_percentile = percentileofscore(historical_iv, current_iv)

# Volatility Skew
skew_25d = iv_25d_put - iv_25d_call

# Term Structure Slope
term_slope = iv_30d - iv_60d
```

### Price Action Features
- RSI (14-period)
- MACD (12, 26, 9)
- Bollinger Band Width
- ATR (14-period)
- Support/Resistance Proximity

### Options Flow Features
- Put/Call Ratio (volume)
- Put/Call Ratio (open interest)
- Gamma Exposure (GEX)
- Unusual Options Activity Score

### Regime Features
- VIX Level
- VIX Term Structure
- SPY Correlation
- Sector Rotation Signals

---

## 🤖 Model Architecture

### Multi-Model Ensemble

```
┌─────────────────────────────────────────────────────────────────┐
│                      Market Data Input                          │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Feature Engineering                          │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐          │
│  │Volatility│ │  Price   │ │ Options  │ │  Regime  │          │
│  │ Features │ │ Features │ │  Flow    │ │ Features │          │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘          │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                   Regime Detection Layer                        │
│              (Hidden Markov Model / VAE)                        │
└─────────────────────────────────────────────────────────────────┘
                              │
          ┌───────────────────┼───────────────────┐
          ▼                   ▼                   ▼
┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐
│   Directional   │ │   Volatility    │ │   Time Spread   │
│     Models      │ │     Models      │ │     Models      │
│  (XGBoost/TFT)  │ │   (LSTM/CNN)    │ │  (LightGBM)     │
└─────────────────┘ └─────────────────┘ └─────────────────┘
          │                   │                   │
          └───────────────────┼───────────────────┘
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                      Meta-Model Layer                           │
│              (Gradient Boosting Stacker)                        │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                 Strategy Ranking & Selection                    │
│  • Expected Return Calculation                                  │
│  • Confidence Scoring                                           │
│  • Risk-Adjusted Ranking                                        │
│  • Constraint Filtering (Capital, Margin, Liquidity)            │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Final Recommendations                        │
│  • Top 3 Strategy Suggestions                                   │
│  • Specific Strike/Expiration Recommendations                   │
│  • Position Sizing (Kelly Criterion)                            │
│  • Greeks & Risk Parameters                                     │
└─────────────────────────────────────────────────────────────────┘
```

### Model Types by Strategy Family

| Strategy Family | Primary Model | Secondary Model | Key Features |
|-----------------|---------------|-----------------|--------------|
| Directional | XGBoost | Temporal Fusion Transformer | Price momentum, vol skew |
| Volatility | LSTM + Attention | LightGBM | IV vs RV spread, term structure |
| Time Spreads | CatBoost | CNN (IV Surface) | Term structure slope, theta |
| Complex | Neural Network | Random Forest | Range probability, vol regime |

---

## 📉 Backtesting

### Key Features
- **Realistic Slippage**: Uses quoted bid-ask spreads
- **Commission Modeling**: Configurable per-contract costs
- **Partial Fills**: Models liquidity constraints
- **Early Assignment**: Handles American option assignment risk
- **Greeks Monitoring**: Real-time portfolio Greeks tracking

### Example Backtest
```python
from src.backtesting import BacktestEngine

engine = BacktestEngine(
    initial_capital=100_000,
    commission_per_contract=0.65,
    slippage_model="quoted_spread",
    risk_manager=GreeksRiskManager(
        max_portfolio_delta=100,
        max_portfolio_gamma=50,
        max_portfolio_vega=1000
    )
)

results = engine.run(
    strategy_signals=model_predictions,
    start_date="2023-01-01",
    end_date="2024-01-01"
)

print(results.summary())
# Sharpe Ratio: 1.45
# Sortino Ratio: 2.12
# Max Drawdown: -8.3%
# Win Rate: 62.4%
# Profit Factor: 1.78
```

---

## 🚢 Deployment

### Docker Deployment
```bash
docker-compose up -d
```

### API Endpoints
```
POST /api/v1/predict
GET  /api/v1/strategies
GET  /api/v1/health
GET  /api/v1/metrics
```

### Monitoring
- Model drift detection
- Feature distribution monitoring
- Prediction calibration tracking
- Automatic retraining triggers

---

## 🧪 Testing

```bash
# Run all tests
pytest tests/

# Run with coverage
pytest --cov=src tests/

# Run specific test module
pytest tests/test_feature_engineering.py
```

---

## 📖 References

### Books
- Natenberg, S. (2014). *Option Volatility and Pricing: Advanced Trading Strategies and Techniques*
- Hull, J. C. (2017). *Options, Futures, and Other Derivatives*
- Sinclair, E. (2013). *Volatility Trading*

### Papers
- Black, F., & Scholes, M. (1973). The Pricing of Options and Corporate Liabilities
- Heston, S. L. (1993). A Closed-Form Solution for Options with Stochastic Volatility

### Online Resources
- [CBOE Options Institute](https://www.cboe.com/education/)
- [Options Playbook](https://www.optionsplaybook.com/)

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🤝 Contributing

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

---

## ⚠️ Disclaimer

This software is for educational and research purposes only. Options trading involves substantial risk of loss and is not suitable for all investors. Past performance is not indicative of future results. Always conduct your own research and consult with a qualified financial advisor before making investment decisions.

---

<p align="center">
  Made with ❤️ for the options trading community
</p>
