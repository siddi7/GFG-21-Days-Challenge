# 06 Applying Deep Learning to Time Series Data

## Overview

This project implements deep learning techniques for time series forecasting, including Transformer-based models, LSTM networks, and advanced architectures for multi-horizon forecasting with uncertainty quantification.

## Dataset

- **Primary**: Monash Time Series Repository - https://forecastingdata.org/
- **Energy Data**: Load forecasting datasets, weather data
- **Size**: 30+ datasets, various frequencies (hourly, daily, monthly)

## Novel Approach

Our implementation includes:
1. Transformer-based architectures for long-term dependencies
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
python main.py --dataset electricity --model transformer
```

To perform forecasting:
```bash
python main.py --mode forecast --model_path models/best_model.pth --horizon 24
```

## Results

Transformer-based models achieve state-of-the-art performance on time series forecasting benchmarks with uncertainty quantification.