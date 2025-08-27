"""
Report Generator for Autonomous Market Analyst
"""
from typing import Dict, Any, List

class ReportGenerator:
    def __init__(self):
        """Initialize report generator"""
        pass
    
    async def generate(self, asset: str, market_data: Dict[str, Any], 
                      technical_analysis: Dict[str, Any],
                      sentiment_analysis: Dict[str, Any],
                      risk_assessment: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate comprehensive market analysis report
        
        Parameters:
        asset (str): Asset symbol
        market_data (dict): Market data
        technical_analysis (dict): Technical analysis results
        sentiment_analysis (dict): Sentiment analysis results
        risk_assessment (dict): Risk assessment results
        
        Returns:
        dict: Generated report
        """
        report = {
            "title": f"Market Analysis Report: {asset}",
            "executive_summary": self._generate_executive_summary(
                asset, technical_analysis, sentiment_analysis, risk_assessment
            ),
            "company_overview": self._generate_company_overview(asset, market_data),
            "technical_analysis": self._generate_technical_section(technical_analysis),
            "sentiment_analysis": self._generate_sentiment_section(sentiment_analysis),
            "risk_assessment": self._generate_risk_section(risk_assessment),
            "investment_outlook": self._generate_investment_outlook(
                technical_analysis, sentiment_analysis, risk_assessment
            ),
            "recommendations": self._generate_recommendations(
                technical_analysis, sentiment_analysis, risk_assessment
            ),
            "disclaimer": self._generate_disclaimer()
        }
        
        return report
    
    def _generate_executive_summary(self, asset: str, 
                                  technical_analysis: Dict[str, Any],
                                  sentiment_analysis: Dict[str, Any],
                                  risk_assessment: Dict[str, Any]) -> str:
        """
        Generate executive summary
        
        Parameters:
        asset (str): Asset symbol
        technical_analysis (dict): Technical analysis results
        sentiment_analysis (dict): Sentiment analysis results
        risk_assessment (dict): Risk assessment results
        
        Returns:
        str: Executive summary
        """
        current_price = technical_analysis.get("current_price", 0)
        price_change = technical_analysis.get("price_change_percent", 0)
        sentiment = sentiment_analysis.get("overall_sentiment", 0)
        risk_level = risk_assessment.get("risk_level", "unknown")
        
        return f"""
This report provides a comprehensive analysis of {asset} stock. The current price is ${current_price:.2f} 
with a {price_change:+.2f}% change. Market sentiment is {'positive' if sentiment > 0 else 'negative' if sentiment < 0 else 'neutral'} 
with a score of {sentiment:.2f}. The overall risk level is assessed as {risk_level}. 

Key technical indicators suggest {'buy' if price_change > 0 else 'sell' if price_change < 0 else 'hold'} signals. 
The analysis combines technical, sentiment, and risk factors to provide a holistic view of the investment opportunity.
        """.strip()
    
    def _generate_company_overview(self, asset: str, market_data: Dict[str, Any]) -> str:
        """
        Generate company overview section
        
        Parameters:
        asset (str): Asset symbol
        market_data (dict): Market data
        
        Returns:
        str: Company overview
        """
        company_name = market_data.get("company_name", asset)
        sector = market_data.get("sector", "Unknown")
        industry = market_data.get("industry", "Unknown")
        market_cap = market_data.get("market_cap", 0)
        financials = market_data.get("financials", {})
        
        overview = f"""
{company_name} ({asset}) operates in the {sector} sector within the {industry} industry. 
The company has a market capitalization of ${market_cap:,}.

Financial Highlights:
"""
        
        if financials:
            revenue = financials.get("revenue", 0)
            net_income = financials.get("net_income", 0)
            eps = financials.get("eps", 0)
            pe_ratio = financials.get("pe_ratio", 0)
            dividend_yield = financials.get("dividend_yield", 0)
            
            overview += f"""
- Revenue: ${revenue:,}
- Net Income: ${net_income:,}
- Earnings Per Share: ${eps:.2f}
- P/E Ratio: {pe_ratio:.2f}
- Dividend Yield: {dividend_yield:.2%}
"""
        else:
            overview += "Financial data not available."
        
        return overview.strip()
    
    def _generate_technical_section(self, technical_analysis: Dict[str, Any]) -> str:
        """
        Generate technical analysis section
        
        Parameters:
        technical_analysis (dict): Technical analysis results
        
        Returns:
        str: Technical analysis section
        """
        if "error" in technical_analysis:
            return f"Technical analysis unavailable: {technical_analysis['error']}"
        
        current_price = technical_analysis.get("current_price", 0)
        price_change = technical_analysis.get("price_change_percent", 0)
        trend = technical_analysis.get("trend", "unknown")
        rsi = technical_analysis.get("rsi", 0)
        ma_7 = technical_analysis.get("moving_averages", {}).get("ma_7", 0)
        ma_30 = technical_analysis.get("moving_averages", {}).get("ma_30", 0)
        volatility = technical_analysis.get("volatility", 0)
        signals = technical_analysis.get("signals", [])
        
        section = f"""
Current Price: ${current_price:.2f} ({price_change:+.2f}%)
Trend: {trend.capitalize()}
RSI: {rsi:.2f}
7-Day Moving Average: ${ma_7:.2f}
30-Day Moving Average: ${ma_30:.2f}
Volatility: {volatility:.4f}

Key Technical Signals:
"""
        
        for signal in signals:
            section += f"- {signal}\n"
        
        return section.strip()
    
    def _generate_sentiment_section(self, sentiment_analysis: Dict[str, Any]) -> str:
        """
        Generate sentiment analysis section
        
        Parameters:
        sentiment_analysis (dict): Sentiment analysis results
        
        Returns:
        str: Sentiment analysis section
        """
        overall_sentiment = sentiment_analysis.get("overall_sentiment", 0)
        sentiment_trend = sentiment_analysis.get("sentiment_trend", "unknown")
        confidence = sentiment_analysis.get("confidence", 0)
        key_events = sentiment_analysis.get("key_events", [])
        analysis = sentiment_analysis.get("analysis", "")
        
        section = f"""
Overall Sentiment: {overall_sentiment:.2f} ({'Positive' if overall_sentiment > 0 else 'Negative' if overall_sentiment < 0 else 'Neutral'})
Sentiment Trend: {sentiment_trend.capitalize()}
Confidence Level: {confidence:.2f}

{analysis}

Key Market Events:
"""
        
        if key_events:
            for event in key_events:
                section += f"- {event['date']}: {event['title']} (Sentiment: {event['sentiment']:.2f}, Impact: {event['impact'].capitalize()})\n"
        else:
            section += "No significant events detected.\n"
        
        return section.strip()
    
    def _generate_risk_section(self, risk_assessment: Dict[str, Any]) -> str:
        """
        Generate risk assessment section
        
        Parameters:
        risk_assessment (dict): Risk assessment results
        
        Returns:
        str: Risk assessment section
        """
        risk_score = risk_assessment.get("risk_score", 0)
        risk_level = risk_assessment.get("risk_level", "unknown")
        components = risk_assessment.get("components", {})
        recommendations = risk_assessment.get("recommendations", [])
        
        section = f"""
Overall Risk Score: {risk_score:.2f}/1.00 ({risk_level.capitalize()} Risk)

Risk Components:
"""
        
        for component_name, component_data in components.items():
            component_score = component_data.get("score", 0)
            component_level = component_data.get("level", "unknown")
            section += f"- {component_name.replace('_', ' ').title()}: {component_score:.2f} ({component_level.capitalize()})\n"
        
        section += "\nRisk Recommendations:\n"
        
        for recommendation in recommendations:
            section += f"- {recommendation}\n"
        
        return section.strip()
    
    def _generate_investment_outlook(self, technical_analysis: Dict[str, Any],
                                   sentiment_analysis: Dict[str, Any],
                                   risk_assessment: Dict[str, Any]) -> str:
        """
        Generate investment outlook section
        
        Parameters:
        technical_analysis (dict): Technical analysis results
        sentiment_analysis (dict): Sentiment analysis results
        risk_assessment (dict): Risk assessment results
        
        Returns:
        str: Investment outlook section
        """
        price_change = technical_analysis.get("price_change_percent", 0)
        trend = technical_analysis.get("trend", "unknown")
        sentiment = sentiment_analysis.get("overall_sentiment", 0)
        sentiment_trend = sentiment_analysis.get("sentiment_trend", "unknown")
        risk_level = risk_assessment.get("risk_level", "unknown")
        
        outlook = "Investment Outlook:\n\n"
        
        # Technical outlook
        if price_change > 2:
            outlook += "Technically, the asset is showing strong upward momentum.\n"
        elif price_change < -2:
            outlook += "Technically, the asset is showing downward pressure.\n"
        else:
            outlook += "Technically, the asset is showing mixed signals.\n"
        
        # Sentiment outlook
        if sentiment > 0.3:
            outlook += "Market sentiment is positive, supporting potential upside.\n"
        elif sentiment < -0.3:
            outlook += "Market sentiment is negative, indicating potential downside.\n"
        else:
            outlook += "Market sentiment is neutral, suggesting limited directional bias.\n"
        
        # Risk outlook
        if risk_level == "high":
            outlook += "High risk level suggests caution and potential for significant volatility.\n"
        elif risk_level == "medium":
            outlook += "Medium risk level indicates balanced risk-reward profile.\n"
        else:
            outlook += "Low risk level suggests stability with limited downside.\n"
        
        # Overall outlook
        bullish_factors = sum([
            price_change > 0,
            trend == "bullish",
            sentiment > 0,
            risk_level == "low"
        ])
        
        bearish_factors = sum([
            price_change < 0,
            trend == "bearish",
            sentiment < 0,
            risk_level == "high"
        ])
        
        if bullish_factors > bearish_factors:
            outlook += "\nOverall outlook is bullish with favorable technical and sentiment factors."
        elif bearish_factors > bullish_factors:
            outlook += "\nOverall outlook is bearish with negative technical and sentiment factors."
        else:
            outlook += "\nOverall outlook is mixed with conflicting signals across different analysis dimensions."
        
        return outlook
    
    def _generate_recommendations(self, technical_analysis: Dict[str, Any],
                                sentiment_analysis: Dict[str, Any],
                                risk_assessment: Dict[str, Any]) -> List[str]:
        """
        Generate investment recommendations
        
        Parameters:
        technical_analysis (dict): Technical analysis results
        sentiment_analysis (dict): Sentiment analysis results
        risk_assessment (dict): Risk assessment results
        
        Returns:
        list: Investment recommendations
        """
        recommendations = []
        
        # Technical recommendations
        trend = technical_analysis.get("trend", "unknown")
        rsi = technical_analysis.get("rsi", 50)
        signals = technical_analysis.get("signals", [])
        
        if trend == "bullish":
            recommendations.append("Consider initiating long positions on dips.")
        elif trend == "bearish":
            recommendations.append("Consider initiating short positions on rallies.")
        else:
            recommendations.append("Maintain neutral positioning until trend clarifies.")
        
        if rsi and rsi > 70:
            recommendations.append("RSI indicates overbought conditions. Consider taking profits.")
        elif rsi and rsi < 30:
            recommendations.append("RSI indicates oversold conditions. Consider accumulation.")
        
        # Sentiment recommendations
        sentiment = sentiment_analysis.get("overall_sentiment", 0)
        sentiment_trend = sentiment_analysis.get("sentiment_trend", "unknown")
        
        if sentiment > 0.5:
            recommendations.append("Strong positive sentiment supports continued upside potential.")
        elif sentiment < -0.5:
            recommendations.append("Strong negative sentiment suggests downside risk.")
        
        if sentiment_trend == "improving":
            recommendations.append("Sentiment is improving, which may support price appreciation.")
        elif sentiment_trend == "deteriorating":
            recommendations.append("Sentiment is deteriorating, which may pressure prices lower.")
        
        # Risk recommendations
        risk_level = risk_assessment.get("risk_level", "unknown")
        
        if risk_level == "high":
            recommendations.append("Implement strict risk management with tight stop-losses.")
            recommendations.append("Consider reducing position sizes to limit exposure.")
        elif risk_level == "medium":
            recommendations.append("Maintain standard risk management practices.")
        else:
            recommendations.append("Risk environment is favorable for maintaining positions.")
        
        # General recommendations
        recommendations.append("Monitor key technical levels and news developments.")
        recommendations.append("Review position regularly and adjust based on changing conditions.")
        recommendations.append("Ensure portfolio is diversified across multiple assets and sectors.")
        
        return recommendations
    
    def _generate_disclaimer(self) -> str:
        """
        Generate disclaimer section
        
        Returns:
        str: Disclaimer text
        """
        return """
DISCLAIMER: This report is for informational purposes only and should not be considered investment advice. 
Market analysis involves inherent uncertainties and past performance is not indicative of future results. 
Investors should conduct their own research and consult with financial advisors before making investment decisions. 
The analysis is based on available data and methodologies that have limitations and assumptions.
"""