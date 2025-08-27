"""
Technical Analyst for Autonomous Market Analyst
"""
from typing import Dict, Any, List
import numpy as np
import pandas as pd

class TechnicalAnalyst:
    def __init__(self):
        """Initialize technical analyst"""
        pass
    
    async def analyze(self, market_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Perform technical analysis on market data
        
        Parameters:
        market_data (dict): Market data from data collector
        
        Returns:
        dict: Technical analysis results
        """
        # Extract price data
        price_history = market_data.get("price_history", {})
        prices = list(price_history.values())
        dates = list(price_history.keys())
        
        if not prices:
            return {"error": "No price data available"}
        
        # Calculate basic metrics
        current_price = prices[-1]
        previous_price = prices[-2] if len(prices) > 1 else prices[0]
        price_change = current_price - previous_price
        price_change_percent = (price_change / previous_price) * 100 if previous_price != 0 else 0
        
        # Calculate moving averages
        ma_7 = self._calculate_moving_average(prices, 7)
        ma_30 = self._calculate_moving_average(prices, 30)
        
        # Calculate RSI
        rsi = self._calculate_rsi(prices)
        
        # Calculate volatility
        volatility = self._calculate_volatility(prices)
        
        # Trend analysis
        trend = self._analyze_trend(prices)
        
        # Support and resistance levels
        support, resistance = self._calculate_support_resistance(prices)
        
        # Volume analysis
        volume_history = market_data.get("volume_history", {})
        volumes = list(volume_history.values())
        avg_volume = np.mean(volumes) if volumes else 0
        current_volume = volumes[-1] if volumes else 0
        volume_ratio = current_volume / avg_volume if avg_volume != 0 else 0
        
        return {
            "current_price": current_price,
            "price_change": round(price_change, 2),
            "price_change_percent": round(price_change_percent, 2),
            "moving_averages": {
                "ma_7": round(ma_7, 2) if ma_7 else None,
                "ma_30": round(ma_30, 2) if ma_30 else None
            },
            "rsi": round(rsi, 2) if rsi else None,
            "volatility": round(volatility, 4) if volatility else None,
            "trend": trend,
            "support_resistance": {
                "support": round(support, 2) if support else None,
                "resistance": round(resistance, 2) if resistance else None
            },
            "volume_analysis": {
                "current_volume": current_volume,
                "average_volume": round(avg_volume, 0),
                "volume_ratio": round(volume_ratio, 2)
            },
            "signals": self._generate_signals(
                current_price, ma_7, ma_30, rsi, trend, volume_ratio
            )
        }
    
    def _calculate_moving_average(self, prices: List[float], period: int) -> float:
        """
        Calculate moving average
        
        Parameters:
        prices (list): List of prices
        period (int): Period for moving average
        
        Returns:
        float: Moving average
        """
        if len(prices) < period:
            return None
        return np.mean(prices[-period:])
    
    def _calculate_rsi(self, prices: List[float], period: int = 14) -> float:
        """
        Calculate RSI (Relative Strength Index)
        
        Parameters:
        prices (list): List of prices
        period (int): Period for RSI calculation
        
        Returns:
        float: RSI value
        """
        if len(prices) < period + 1:
            return None
        
        # Calculate price changes
        deltas = np.diff(prices)
        
        # Separate gains and losses
        gains = np.where(deltas > 0, deltas, 0)
        losses = np.where(deltas < 0, -deltas, 0)
        
        # Calculate average gains and losses
        avg_gain = np.mean(gains[-period:])
        avg_loss = np.mean(losses[-period:])
        
        if avg_loss == 0:
            return 100
        
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def _calculate_volatility(self, prices: List[float]) -> float:
        """
        Calculate price volatility
        
        Parameters:
        prices (list): List of prices
        
        Returns:
        float: Volatility measure
        """
        if len(prices) < 2:
            return None
        returns = np.diff(prices) / prices[:-1]
        return np.std(returns)
    
    def _analyze_trend(self, prices: List[float]) -> str:
        """
        Analyze price trend
        
        Parameters:
        prices (list): List of prices
        
        Returns:
        str: Trend description
        """
        if len(prices) < 2:
            return "neutral"
        
        # Simple trend analysis based on recent price movement
        recent_prices = prices[-10:] if len(prices) >= 10 else prices
        price_change = recent_prices[-1] - recent_prices[0]
        
        if price_change > 0:
            return "bullish"
        elif price_change < 0:
            return "bearish"
        else:
            return "neutral"
    
    def _calculate_support_resistance(self, prices: List[float]) -> tuple:
        """
        Calculate support and resistance levels
        
        Parameters:
        prices (list): List of prices
        
        Returns:
        tuple: (support, resistance) levels
        """
        if len(prices) < 2:
            return (None, None)
        
        support = np.min(prices)
        resistance = np.max(prices)
        return (support, resistance)
    
    def _generate_signals(self, current_price: float, ma_7: float, ma_30: float, 
                         rsi: float, trend: str, volume_ratio: float) -> List[str]:
        """
        Generate trading signals based on technical indicators
        
        Parameters:
        current_price (float): Current price
        ma_7 (float): 7-day moving average
        ma_30 (float): 30-day moving average
        rsi (float): RSI value
        trend (str): Price trend
        volume_ratio (float): Current volume to average volume ratio
        
        Returns:
        list: Trading signals
        """
        signals = []
        
        # Moving average crossover signals
        if ma_7 and ma_30:
            if ma_7 > ma_30:
                signals.append("Bullish crossover: 7-day MA above 30-day MA")
            else:
                signals.append("Bearish crossover: 7-day MA below 30-day MA")
        
        # RSI signals
        if rsi:
            if rsi > 70:
                signals.append("Overbought: RSI above 70")
            elif rsi < 30:
                signals.append("Oversold: RSI below 30")
        
        # Trend signals
        if trend == "bullish":
            signals.append("Bullish trend detected")
        elif trend == "bearish":
            signals.append("Bearish trend detected")
        
        # Volume signals
        if volume_ratio > 1.5:
            signals.append("High volume: Above average trading activity")
        elif volume_ratio < 0.5:
            signals.append("Low volume: Below average trading activity")
        
        return signals if signals else ["No strong signals detected"]