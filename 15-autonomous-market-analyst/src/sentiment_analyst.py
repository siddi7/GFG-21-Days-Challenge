"""
Sentiment Analyst for Autonomous Market Analyst
"""
from typing import Dict, Any, List
import numpy as np

class SentimentAnalyst:
    def __init__(self):
        """Initialize sentiment analyst"""
        pass
    
    async def analyze(self, market_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze market sentiment from news and social media
        
        Parameters:
        market_data (dict): Market data from data collector
        
        Returns:
        dict: Sentiment analysis results
        """
        # Extract news sentiment data
        news_sentiment = market_data.get("news_sentiment", [])
        
        if not news_sentiment:
            return {
                "overall_sentiment": 0.0,
                "sentiment_trend": "neutral",
                "confidence": 0.5,
                "key_events": [],
                "analysis": "No sentiment data available"
            }
        
        # Calculate overall sentiment
        sentiments = [item.get("sentiment", 0) for item in news_sentiment]
        overall_sentiment = np.mean(sentiments) if sentiments else 0.0
        
        # Determine sentiment trend
        sentiment_trend = self._determine_trend(sentiments)
        
        # Calculate confidence (based on consistency of sentiment)
        sentiment_std = np.std(sentiments) if len(sentiments) > 1 else 0
        confidence = max(0.1, 1.0 - sentiment_std)  # Higher consistency = higher confidence
        
        # Extract key events
        key_events = self._extract_key_events(news_sentiment)
        
        # Generate analysis
        analysis = self._generate_sentiment_analysis(
            overall_sentiment, sentiment_trend, key_events
        )
        
        return {
            "overall_sentiment": round(overall_sentiment, 3),
            "sentiment_trend": sentiment_trend,
            "confidence": round(confidence, 3),
            "key_events": key_events,
            "analysis": analysis
        }
    
    def _determine_trend(self, sentiments: List[float]) -> str:
        """
        Determine sentiment trend
        
        Parameters:
        sentiments (list): List of sentiment scores
        
        Returns:
        str: Sentiment trend
        """
        if len(sentiments) < 2:
            return "neutral"
        
        # Compare recent sentiment to older sentiment
        recent_sentiment = np.mean(sentiments[-2:]) if len(sentiments) >= 2 else sentiments[-1]
        older_sentiment = np.mean(sentiments[:-2]) if len(sentiments) > 2 else sentiments[0]
        
        difference = recent_sentiment - older_sentiment
        
        if difference > 0.1:
            return "improving"
        elif difference < -0.1:
            return "deteriorating"
        else:
            return "stable"
    
    def _extract_key_events(self, news_sentiment: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Extract key events from news sentiment data
        
        Parameters:
        news_sentiment (list): News sentiment data
        
        Returns:
        list: Key events
        """
        key_events = []
        
        for item in news_sentiment:
            # Consider events with strong sentiment as key events
            sentiment = item.get("sentiment", 0)
            if abs(sentiment) > 0.5:  # Strong sentiment threshold
                key_events.append({
                    "date": item.get("date", ""),
                    "title": item.get("title", ""),
                    "sentiment": sentiment,
                    "source": item.get("source", ""),
                    "impact": self._assess_impact(sentiment)
                })
        
        return key_events
    
    def _assess_impact(self, sentiment: float) -> str:
        """
        Assess impact level based on sentiment strength
        
        Parameters:
        sentiment (float): Sentiment score
        
        Returns:
        str: Impact level
        """
        abs_sentiment = abs(sentiment)
        if abs_sentiment > 0.7:
            return "high"
        elif abs_sentiment > 0.4:
            return "medium"
        else:
            return "low"
    
    def _generate_sentiment_analysis(self, overall_sentiment: float, 
                                   sentiment_trend: str, 
                                   key_events: List[Dict[str, Any]]) -> str:
        """
        Generate sentiment analysis summary
        
        Parameters:
        overall_sentiment (float): Overall sentiment score
        sentiment_trend (str): Sentiment trend
        key_events (list): Key events
        
        Returns:
        str: Sentiment analysis summary
        """
        # Determine sentiment description
        if overall_sentiment > 0.2:
            sentiment_desc = "positive"
        elif overall_sentiment < -0.2:
            sentiment_desc = "negative"
        else:
            sentiment_desc = "neutral"
        
        # Generate analysis text
        analysis = f"Market sentiment is currently {sentiment_desc} with a score of {overall_sentiment:.2f}. "
        analysis += f"The sentiment trend is {sentiment_trend}. "
        
        if key_events:
            positive_events = [e for e in key_events if e["sentiment"] > 0]
            negative_events = [e for e in key_events if e["sentiment"] < 0]
            
            if positive_events:
                analysis += f"There are {len(positive_events)} positive key events. "
            if negative_events:
                analysis += f"There are {len(negative_events)} negative key events. "
        else:
            analysis += "No significant key events detected. "
        
        return analysis