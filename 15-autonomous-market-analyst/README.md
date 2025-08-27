# 15 Autonomous Market Analyst

## Overview

This project implements an autonomous market analyst system that uses AI agents to perform comprehensive financial market analysis, generate investment insights, predict market trends, and provide risk assessments while coordinating between specialized agents for different analysis tasks.

## Dataset

- **Financial News**: Reuters, Bloomberg API feeds
- **Market Data**: Yahoo Finance, Alpha Vantage APIs
- **Economic Indicators**: FRED (Federal Reserve Economic Data)
- **Social Sentiment**: Twitter/Reddit financial discussions
- **Size**: Real-time streaming data, historical 10+ years

## Novel Approach

Our implementation includes:
1. Multi-agent framework with specialized roles (Data Collector, Technical Analyst, Sentiment Analyst, Risk Assessor, Report Generator)
2. Real-time financial data streaming pipeline
3. NLP models for news and social media sentiment analysis
4. Time series forecasting with LSTM/Transformer models
5. Portfolio optimization and risk modeling
6. Automated insight generation and visualization
7. Historical performance validation and strategy optimization

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

To analyze a specific market or asset:
```bash
python main.py --asset "AAPL" --period "1y"
```

To run the web interface:
```bash
streamlit run app.py
```

## Project Structure

```
15-autonomous-market-analyst/
├── main.py                 # Main entry point
├── app.py                  # Streamlit web interface
├── requirements.txt        # Project dependencies
├── README.md               # Project documentation
├── data/                   # Sample data files
│   └── sample_market_data.json  # Sample market data
└── src/
    ├── agent_manager.py    # Agent coordination and management
    ├── data_collector.py   # Financial data collection
    ├── technical_analyst.py  # Technical analysis
    ├── sentiment_analyst.py  # Sentiment analysis
    ├── risk_assessor.py    # Risk assessment
    ├── report_generator.py # Report generation
    ├── forecasting.py      # Market forecasting
    └── utils.py            # Utility functions
```

## Results

The autonomous market analyst can perform comprehensive market analysis with high accuracy, providing investment insights, trend predictions, and risk assessments. The multi-agent approach allows for parallel processing and specialized expertise in different areas of financial analysis.