"""
Market Forecasting Module for Autonomous Market Analyst
"""
from typing import Dict, Any, List
import numpy as np
from datetime import datetime, timedelta

class MarketForecaster:
    def __init__(self):
        """Initialize market forecaster"""
        pass
    
    async def forecast(self, market_data: Dict[str, Any], 
                      periods: int = 30) -> Dict[str, Any]:
        """
        Generate market forecasts
        
        Parameters:
        market_data (dict): Historical market data
        periods (int): Number of periods to forecast
        
        Returns:
        dict: Forecast results
        """
        # Extract price history
        price_history = market_data.get("price_history", {})
        prices = list(price_history.values())
        dates = list(price_history.keys())
        
        if len(prices) < 10:
            return {
                "error": "Insufficient data for forecasting",
                "forecast": None
            }
        
        # Generate forecasts using different methods
        time_series_forecast = self._time_series_forecast(prices, periods)
        trend_forecast = self._trend_forecast(prices, periods)
        momentum_forecast = self._momentum_forecast(prices, periods)
        
        # Ensemble forecast (average of methods)
        ensemble_forecast = self._ensemble_forecast(
            [time_series_forecast, trend_forecast, momentum_forecast]
        )
        
        # Calculate confidence intervals
        confidence_intervals = self._calculate_confidence_intervals(
            ensemble_forecast, prices
        )
        
        # Generate forecast summary
        forecast_summary = self._generate_forecast_summary(
            ensemble_forecast, confidence_intervals
        )
        
        return {
            "forecast": ensemble_forecast,
            "confidence_intervals": confidence_intervals,
            "summary": forecast_summary,
            "methods": {
                "time_series": time_series_forecast,
                "trend": trend_forecast,
                "momentum": momentum_forecast
            }
        }
    
    def _time_series_forecast(self, prices: List[float], periods: int) -> List[float]:
        """
        Simple time series forecast using moving averages
        
        Parameters:
        prices (list): Historical prices
        periods (int): Number of periods to forecast
        
        Returns:
        list: Forecasted prices
        """
        if len(prices) < 5:
            return [prices[-1]] * periods  # Simple repetition
        
        # Calculate moving average
        ma = np.mean(prices[-5:])  # 5-period MA
        
        # Forecast based on recent trend
        recent_change = (prices[-1] - prices[-5]) / 5  # Average change
        
        forecast = []
        last_price = prices[-1]
        
        for i in range(periods):
            next_price = last_price + recent_change * (i + 1)
            forecast.append(max(0, next_price))  # Ensure non-negative prices
            last_price = next_price
        
        return forecast
    
    def _trend_forecast(self, prices: List[float], periods: int) -> List[float]:
        """
        Trend-based forecast using linear regression
        
        Parameters:
        prices (list): Historical prices
        periods (int): Number of periods to forecast
        
        Returns:
        list: Forecasted prices
        """
        if len(prices) < 10:
            return self._time_series_forecast(prices, periods)
        
        # Simple linear regression
        x = np.arange(len(prices))
        y = np.array(prices)
        
        # Calculate slope and intercept
        slope, intercept = np.polyfit(x, y, 1)
        
        # Generate forecast
        forecast = []
        for i in range(1, periods + 1):
            next_price = slope * (len(prices) + i) + intercept
            forecast.append(max(0, next_price))  # Ensure non-negative prices
        
        return forecast
    
    def _momentum_forecast(self, prices: List[float], periods: int) -> List[float]:
        """
        Momentum-based forecast
        
        Parameters:
        prices (list): Historical prices
        periods (int): Number of periods to forecast
        
        Returns:
        list: Forecasted prices
        """
        if len(prices) < 3:
            return [prices[-1]] * periods
        
        # Calculate recent momentum
        recent_returns = [(prices[i] - prices[i-1]) / prices[i-1] 
                         for i in range(1, len(prices)) if prices[i-1] != 0]
        
        if not recent_returns:
            return [prices[-1]] * periods
        
        avg_return = np.mean(recent_returns[-10:]) if len(recent_returns) >= 10 else np.mean(recent_returns)
        
        # Generate forecast
        forecast = []
        last_price = prices[-1]
        
        for i in range(periods):
            next_price = last_price * (1 + avg_return)
            forecast.append(max(0, next_price))  # Ensure non-negative prices
            last_price = next_price
        
        return forecast
    
    def _ensemble_forecast(self, forecasts: List[List[float]]) -> List[float]:
        """
        Ensemble forecast by averaging multiple methods
        
        Parameters:
        forecasts (list): List of forecast arrays
        
        Returns:
        list: Ensemble forecast
        """
        if not forecasts or not forecasts[0]:
            return []
        
        # Calculate average of all forecasts
        ensemble = []
        for i in range(len(forecasts[0])):
            values = [forecast[i] for forecast in forecasts if i < len(forecast)]
            if values:
                ensemble.append(np.mean(values))
            else:
                ensemble.append(0)
        
        return ensemble
    
    def _calculate_confidence_intervals(self, forecast: List[float], 
                                     historical_prices: List[float]) -> Dict[str, List[float]]:
        """
        Calculate confidence intervals for forecast
        
        Parameters:
        forecast (list): Forecasted prices
        historical_prices (list): Historical prices
        
        Returns:
        dict: Confidence intervals
        """
        if not forecast or not historical_prices:
            return {"upper": [], "lower": []}
        
        # Calculate historical volatility
        returns = [np.log(historical_prices[i] / historical_prices[i-1]) 
                  for i in range(1, len(historical_prices)) 
                  if historical_prices[i-1] != 0]
        
        if not returns:
            return {"upper": [f * 1.1 for f in forecast], 
                   "lower": [f * 0.9 for f in forecast]}
        
        volatility = np.std(returns) if len(returns) > 1 else 0.05
        
        # Calculate confidence intervals (±1 standard deviation)
        upper_bound = []
        lower_bound = []
        
        for i, price in enumerate(forecast):
            # Scale confidence band with forecast horizon
            horizon_factor = np.sqrt(i + 1)
            confidence_band = price * volatility * horizon_factor
            
            upper_bound.append(price + confidence_band)
            lower_bound.append(max(0, price - confidence_band))  # Ensure non-negative
        
        return {"upper": upper_bound, "lower": lower_bound}
    
    def _generate_forecast_summary(self, forecast: List[float], 
                                 confidence_intervals: Dict[str, List[float]]) -> str:
        """
        Generate forecast summary
        
        Parameters:
        forecast (list): Forecasted prices
        confidence_intervals (dict): Confidence intervals
        
        Returns:
        str: Forecast summary
        """
        if not forecast:
            return "Forecast unavailable due to insufficient data."
        
        current_price = forecast[0] if forecast else 0
        final_price = forecast[-1] if forecast else 0
        price_change = ((final_price - current_price) / current_price * 100) if current_price != 0 else 0
        
        upper_confidence = confidence_intervals.get("upper", [])
        lower_confidence = confidence_intervals.get("lower", [])
        
        upper_range = upper_confidence[-1] if upper_confidence else final_price * 1.1
        lower_range = lower_confidence[-1] if lower_confidence else final_price * 0.9
        
        return f"""
30-day Price Forecast: ${current_price:.2f} → ${final_price:.2f} ({price_change:+.2f}%)
Confidence Range: ${lower_range:.2f} - ${upper_range:.2f}

The forecast suggests {'upward' if price_change > 0 else 'downward' if price_change < 0 else 'neutral'} 
price movement over the next 30 days. Confidence intervals indicate the range within which 
actual prices are likely to fall with approximately 68% probability.
        """.strip()