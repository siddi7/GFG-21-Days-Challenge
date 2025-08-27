# 18 Time Series Forecasting for Energy Demand

## Overview

This project implements a comprehensive energy demand forecasting system that incorporates weather patterns, seasonal trends, and economic indicators to predict multi-horizon energy consumption with uncertainty quantification.

## Dataset

- **Primary**: Monash Time Series Repository - https://forecastingdata.org/
- **Energy Data**: Load forecasting datasets, weather data
- **Size**: 30+ datasets, various frequencies (hourly, daily, monthly)

## Novel Approach

Our implementation includes:
1. Advanced time series forecasting with Transformer-based models
2. LSTM and GRU networks with attention mechanisms
3. Multi-horizon forecasting with uncertainty quantification
4. Feature engineering for temporal patterns and seasonality
5. Ensemble methods combining multiple architectures
6. Real-time forecasting with streaming data
7. Explainable AI for interpreting model decisions

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

To train on a specific dataset:
```bash
python main.py --dataset energy_load --model transformer
```

To perform forecasting:
```bash
python main.py --mode forecast --model_path models/best_model.pth --horizon 24
```

To run the web interface:
```bash
streamlit run app.py
```

## Results

Transformer-based models achieve state-of-the-art performance on time series forecasting benchmarks with uncertainty quantification, providing accurate energy demand predictions with confidence intervals.