"""
Data Collector for Autonomous Market Analyst
"""
from typing import Dict, Any, List
import json
import os
import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta

class DataCollector:
    def __init__(self):
        """Initialize data collector"""
        pass
    
    async def collect_data(self, asset: str, period: str = "1y") -> Dict[str, Any]:
        """
        Collect market data for an asset
        
        Parameters:
        asset (str): Asset symbol
        period (str): Time period for data collection
        
        Returns:
        dict: Collected market data
        """
        # For demonstration, we'll load sample data
        # In a real implementation, this would connect to financial APIs
        
        try:
            # Try to load sample data
            sample_data_path = os.path.join("data", "sample_market_data.json")
            if os.path.exists(sample_data_path):
                with open(sample_data_path, 'r') as f:
                    sample_data = json.load(f)
                
                if asset in sample_data:
                    return sample_data[asset]
                else:
                    # Return first available asset as fallback
                    first_asset = next(iter(sample_data))
                    return sample_data[first_asset]
        except Exception as e:
            print(f"Error loading sample data: {e}")
        
        # Fallback: Generate synthetic data
        return self._generate_synthetic_data(asset)
    
    def _generate_synthetic_data(self, asset: str) -> Dict[str, Any]:
        """
        Generate synthetic market data for demonstration
        
        Parameters:
        asset (str): Asset symbol
        
        Returns:
        dict: Synthetic market data
        """
        # Generate synthetic price history
        price_history = {}
        volume_history = {}
        
        # Start date
        start_date = datetime.now() - timedelta(days=365)
        
        # Generate 12 months of data
        for i in range(12):
            date = (start_date + timedelta(days=30*i)).strftime("%Y-%m-%d")
            # Generate synthetic price (with some randomness)
            base_price = 100 + (i * 5) + (i % 3) * 10
            price = base_price + (i % 5) * 2 - (i % 4) * 1.5
            price_history[date] = round(price, 2)
            
            # Generate synthetic volume
            volume = 50000000 + (i % 3) * 10000000 - (i % 2) * 5000000
            volume_history[date] = volume
        
        # Financial data
        financials = {
            "revenue": 100000000000 + (hash(asset) % 50000000000),
            "net_income": 20000000000 + (hash(asset) % 10000000000),
            "eps": 3.5 + (hash(asset) % 20) / 10,
            "pe_ratio": 20 + (hash(asset) % 10),
            "dividend_yield": 0.01 + (hash(asset) % 5) / 100
        }
        
        # News sentiment
        news_sentiment = [
            {
                "date": (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d"),
                "title": f"{asset} announces strategic partnership",
                "sentiment": 0.65,
                "source": "Financial News"
            },
            {
                "date": (datetime.now() - timedelta(days=15)).strftime("%Y-%m-%d"),
                "title": f"{asset} faces regulatory scrutiny",
                "sentiment": -0.45,
                "source": "Market Watch"
            }
        ]
        
        return {
            "company_name": f"{asset} Corporation",
            "sector": "Technology",
            "industry": "Software",
            "market_cap": 500000000000 + (hash(asset) % 500000000000),
            "price_history": price_history,
            "volume_history": volume_history,
            "financials": financials,
            "news_sentiment": news_sentiment
        }